"""Read PE import names without loading the executable."""
import json,struct,sys
from pathlib import Path


def imports(path):
    data=Path(path).read_bytes();pe=struct.unpack_from('<I',data,0x3c)[0]
    if data[pe:pe+4]!=b'PE\0\0':raise ValueError('Invalid PE file')
    count=struct.unpack_from('<H',data,pe+6)[0]
    optional=pe+24;size=struct.unpack_from('<H',data,pe+20)[0]
    base=112 if struct.unpack_from('<H',data,optional)[0]==0x20b else 96
    sections=[]
    for i in range(count):
        pos=optional+size+i*40
        virtual_size,va,raw_size,raw=struct.unpack_from('<IIII',data,pos+8)
        sections.append((va,max(virtual_size,raw_size),raw))
    def offset(rva):
        for va,length,raw in sections:
            if va<=rva<va+length:return raw+rva-va
        raise ValueError('Unmapped RVA')
    rva=struct.unpack_from('<I',data,optional+base+8)[0]
    if not rva:return []
    pos=offset(rva);names=[]
    while any(data[pos:pos+20]):
        name=offset(struct.unpack_from('<I',data,pos+12)[0])
        names.append(data[name:data.index(b'\0',name)].decode('ascii'))
        pos+=20
    return names


if __name__=='__main__':print(json.dumps(imports(sys.argv[1])))
