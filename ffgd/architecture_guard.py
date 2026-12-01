"""Runtime tripwire for forbidden legacy planners and path restoration calls."""
import sys
import importlib.abc
import os
from pathlib import Path
import hashlib
import marshal


PREFIXES=('ff_prior','v6_lite','tracking_diffusion','ffgd.baselines','ffgd.execution')
_audit_owner=None
_audit_installed=False
_data_extensions={'.npz','.npy','.pt','.pth','.pkl','.pickle','.json','.yaml','.yml','.csv','.h5','.hdf5','.zip'}


class ArchitectureViolation(RuntimeError):
    """Abort the entire experiment; never treat a forbidden call as a bad seed."""


def _file_audit(event,args):
    owner=_audit_owner
    if owner is None or event!='open' or not isinstance(args[0],(str,bytes,os.PathLike)):return
    filename,mode,flags=args
    # Windows exposes O_RDONLY/WRONLY/RDWR but not O_ACCMODE. O_RDONLY is
    # zero; mask the two write flags to distinguish read-only and read-write.
    access_mask=os.O_WRONLY|os.O_RDWR
    reading=('r' in mode or '+' in mode) if isinstance(mode,str) else (flags & access_mask)!=os.O_WRONLY
    if not reading:return
    resolved=os.path.normcase(os.path.abspath(os.fsdecode(filename)))
    # Zip/NPZ creation opens w+b for seeking while writing. O_TRUNC guarantees
    # no prior contents are consumed, and only this fresh run's output is allowed.
    if flags & os.O_TRUNC and owner.output_directory is not None and resolved.startswith(owner.output_directory+os.sep):
        owner.created_outputs.add(resolved);return
    owner.reads.add(resolved)
    if owner.allowed_data_reads is not None and Path(resolved).suffix.lower() in _data_extensions and resolved not in owner.allowed_data_reads:
        owner.blocked.append('data_read:'+resolved)
        raise ArchitectureViolation('UNDECLARED_PLANNER_DATA_READ: '+resolved)


class LegacySentinel(importlib.abc.MetaPathFinder):
    def __init__(self,allowed_data_reads=None,output_directory=None,call_backend='profile',*,allow_comparison=False):
        if call_backend not in ('profile','trace'):raise ValueError('unknown call-audit backend')
        self.call_backend=call_backend
        self.forbidden_prefixes=tuple(name for name in PREFIXES if not allow_comparison or name!='ffgd.baselines')
        self.calls=0;self.modules=set();self.blocked=[];self.reads=set();self.methods={};self.created_outputs=set()
        self.allowed_data_reads=None if allowed_data_reads is None else {os.path.normcase(os.path.abspath(p)) for p in allowed_data_reads}
        # CPython's import machinery probes this exact standard-library archive,
        # including when it does not exist. It is interpreter code, not planner
        # trajectory data; never allow arbitrary zip files or whole directories.
        archive=Path(sys.base_prefix)/f'python{sys.version_info.major}{sys.version_info.minor}.zip'
        self.runtime_code_archives={os.path.normcase(os.path.abspath(archive))}
        if self.allowed_data_reads is not None:self.allowed_data_reads.update(self.runtime_code_archives)
        self.output_directory=None if output_directory is None else os.path.normcase(os.path.abspath(output_directory))

    def find_spec(self,fullname,path=None,target=None):
        if fullname.startswith(self.forbidden_prefixes):
            self.blocked.append(fullname);raise ArchitectureViolation('LEGACY_IMPORT_SENTINEL: '+fullname)
        return None

    def profile(self,frame,event,arg):
        if event!='call':return
        name=frame.f_globals.get('__name__','')
        if name.startswith(self.forbidden_prefixes):
            self.blocked.append(name+'.'+frame.f_code.co_name);raise ArchitectureViolation('LEGACY_CALL_SENTINEL: '+self.blocked[-1])
        if name.startswith('ffgd.'):
            self.calls+=1;self.modules.add(name)
            key=(name,frame.f_code.co_name,frame.f_code.co_filename,frame.f_code.co_firstlineno)
            if key not in self.methods:self.methods[key]=hashlib.sha256(marshal.dumps(frame.f_code)).hexdigest()

    def __enter__(self):
        global _audit_owner,_audit_installed
        if _audit_owner is not None:raise RuntimeError('nested planner sentinel is unsupported')
        if not _audit_installed:sys.addaudithook(_file_audit);_audit_installed=True
        _audit_owner=self
        self.previous=sys.getprofile() if self.call_backend=='profile' else sys.gettrace()
        sys.meta_path.insert(0,self)
        if self.call_backend=='profile':sys.setprofile(self.profile)
        else:sys.settrace(self.profile)
        return self

    def __exit__(self,*args):
        global _audit_owner
        _audit_owner=None
        if self.call_backend=='profile':sys.setprofile(self.previous)
        else:sys.settrace(self.previous)
        sys.meta_path.remove(self)
        if self.blocked and args[0] is None:
            raise ArchitectureViolation('ARCHITECTURE_VIOLATION_CAUGHT_INSIDE_PLANNER: '+self.blocked[0])

    def report(self):
        identities=[]
        for name in sorted(self.modules):
            module=sys.modules.get(name);filename=getattr(module,'__file__',None)
            if filename is None:
                identities.append(dict(module=name,path=None,on_disk_source_sha256=None,source_status='UNAVAILABLE_OR_IMPORT_FAILED'));continue
            source=Path(filename)
            identities.append(dict(module=name,path=str(source.resolve()),on_disk_source_sha256=hashlib.sha256(source.read_bytes()).hexdigest()))
        return dict(forbidden_calls=self.blocked,observed_ffgd_calls=self.calls,modules=sorted(self.modules),
                    call_audit_backend=self.call_backend,
                    module_identities=identities,actual_methods=[dict(module=m,function=f,source=p,line=line,executed_code_sha256=self.methods[(m,f,p,line)]) for m,f,p,line in sorted(self.methods)],
                    files_read=sorted(self.reads),file_audit_enforced=self.allowed_data_reads is not None,
                    created_outputs=sorted(self.created_outputs),output_directory=self.output_directory,
                    runtime_code_archives=sorted(self.runtime_code_archives),
                    source_identity_note='Executed bytecode hashes are authoritative for loaded functions; source.zip is the start-time source snapshot. On-disk sources may contain later edits.',
                    allowed_data_reads=sorted(self.allowed_data_reads) if self.allowed_data_reads is not None else None)
