"""Static, read-only PE header features shared by training and inference."""
from struct import unpack_from
from analysis_pe import describe

SCHEMA_VERSION = 'clamp-pe32-x86-v1'
FEATURES = (
 'NumberOfSections','SizeOfOptionalHeader','Characteristics','MajorLinkerVersion',
 'MinorLinkerVersion','SizeOfCode','SizeOfInitializedData','SizeOfUninitializedData',
 'BaseOfCode','SectionAlignment','FileAlignment','MajorOperatingSystemVersion',
 'MinorOperatingSystemVersion','MajorImageVersion','MinorImageVersion',
 'MajorSubsystemVersion','MinorSubsystemVersion','SizeOfImage','SizeOfHeaders',
 'Subsystem','DllCharacteristics','NumberOfRvaAndSizes',
)
def extract(data):
    """Return ordered numeric features or None outside the supported cohort."""
    if describe(data) is None:
        return None
    pos=unpack_from('<I',data,60)[0]
    machine,count=unpack_from('<HH',data,pos+4)
    size,flags=unpack_from('<HH',data,pos+20)
    opt=pos+24
    magic=unpack_from('<H',data,opt)[0]
    # The training corpus is specifically PE32 x86; do not generalize to PE32+.
    if machine!=332 or magic!=267 or size<96:
        return None
    def u32(off): return unpack_from('<I',data,opt+off)[0]
    def u16(off): return unpack_from('<H',data,opt+off)[0]
    return (count,size,flags,data[opt+2],data[opt+3],u32(4),u32(8),u32(12),
            u32(20),u32(32),u32(36),u16(40),u16(42),u16(44),u16(46),
            u16(48),u16(50),u32(56),u32(60),u16(68),u16(70),u32(92))
