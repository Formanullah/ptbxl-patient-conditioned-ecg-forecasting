import re, zipfile
src = zipfile.ZipFile("case_blank.pptx")
parts = {n: src.read(n) for n in src.namelist()}

def write(name, drop=(), edit=None):
    with zipfile.ZipFile(name, "w", zipfile.ZIP_DEFLATED) as z:
        for n, d in parts.items():
            if any(k in n for k in drop):
                continue
            if edit:
                d = edit(n, d)
            z.writestr(n, d)

def no_notes(n, d):
    s = d.decode()
    s = re.sub(r'<Override PartName="/ppt/notes[^>]*/>', "", s)
    s = re.sub(r'<Relationship [^>]*notes[^>]*/>', "", s)
    s = re.sub(r"<p:notesMasterIdLst>.*?</p:notesMasterIdLst>", "", s)
    s = re.sub(r'<Override PartName="/ppt/theme/theme2.xml"[^>]*/>', "", s)
    return s.encode()

def no_docprops(n, d):
    s = d.decode()
    s = re.sub(r'<Override PartName="/docProps[^>]*/>', "", s)
    s = re.sub(r'<Relationship [^>]*docProps[^>]*/>', "", s)
    return s.encode()

write("v_nonotes.pptx", ("notesMaster", "notesSlide", "theme2"), no_notes)
write("v_nodocprops.pptx", ("docProps",), no_docprops)
write("v_both.pptx", ("notesMaster", "notesSlide", "theme2", "docProps"), lambda n, d: no_docprops(n, no_notes(n, d)))
