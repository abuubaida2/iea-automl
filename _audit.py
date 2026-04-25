import re
with open('generate_paper.py', 'r', encoding='utf-8') as f:
    content = f.read()
    lines = content.split('\n')

print('=== FIGURE CAPTIONS (in order of appearance) ===')
for i, line in enumerate(lines):
    m = re.search(r'(Figure [\w.]+)\.\s', line)
    if m and 'add_caption' in line:
        print(f'  Line {i+1}: {m.group(1)}  ->  {line.strip()[:100]}')

print()
print('=== TABLE CAPTIONS (in order of appearance) ===')
for i, line in enumerate(lines):
    m = re.search(r'(Table \d+)\.\s', line)
    if m and 'add_caption' in line:
        print(f'  Line {i+1}: {m.group(1)}  ->  {line.strip()[:100]}')

print()
print('=== ALL FIGURE REFS (in-text, not captions) ===')
for i, line in enumerate(lines):
    refs = re.findall(r'Figure [\w.]+', line)
    if refs and 'add_caption' not in line:
        print(f'  Line {i+1}: {refs}  ->  {line.strip()[:100]}')

print()
print('=== ALL TABLE REFS (in-text, not captions) ===')
for i, line in enumerate(lines):
    refs = re.findall(r'Table \d+', line)
    if refs and 'add_caption' not in line:
        print(f'  Line {i+1}: {refs}  ->  {line.strip()[:100]}')

print()
print('=== ALL EQUATION REFS (Eq. (N)) ===')
for i, line in enumerate(lines):
    refs = re.findall(r'Eq\.\s*\([\d\-]+\)', line)
    if refs:
        print(f'  Line {i+1}: {refs}  ->  {line.strip()[:100]}')

print()
print('=== EQUATION COUNTER CALLS (eq(doc,...) in order) ===')
eq_count = 0
for i, line in enumerate(lines):
    stripped = line.strip()
    if stripped.startswith('eq(doc,'):
        eq_count += 1
        print(f'  Eq ({eq_count}): Line {i+1}: {stripped[:80]}')
print(f'Total equations: {eq_count}')

print()
print('=== REFERENCES ARRAY NUMBERS ===')
in_refs = False
for i, line in enumerate(lines):
    if 'REFERENCES' in line and '=' in line:
        in_refs = True
    if in_refs:
        m = re.match(r'\s*"?\[(\d+)\]', line)
        if m:
            print(f'  Ref [{m.group(1)}]: Line {i+1}')
    if in_refs and line.strip() == ']':
        in_refs = False
        break

print()
print('=== IN-TEXT CITATIONS (not in REFERENCES array) ===')
in_refs = False
for i, line in enumerate(lines):
    if 'REFERENCES' in line and '=' in line:
        in_refs = True
    if in_refs and line.strip() == ']':
        in_refs = False
        continue
    if in_refs:
        continue
    cites = re.findall(r'\[(\d+(?:,\s*\d+)*)\]', line)
    if cites:
        print(f'  Line {i+1}: {cites}  ->  {line.strip()[:100]}')
