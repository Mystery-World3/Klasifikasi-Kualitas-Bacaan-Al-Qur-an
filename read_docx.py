import docx

doc = docx.Document(r'E:\Skripsi\project_skripsi sscl\SKRIPSI.docx')

# Save to text file to avoid encoding issues
with open('draft_content.txt', 'w', encoding='utf-8') as f:
    for p in doc.paragraphs:
        if p.text.strip():
            f.write(p.text + '\n')
    
    # Also extract tables
    f.write('\n\n=== TABLES ===\n')
    for i, table in enumerate(doc.tables):
        f.write(f'\nTable {i+1}:\n')
        for row in table.rows:
            row_text = [cell.text for cell in row.cells]
            f.write(' | '.join(row_text) + '\n')

print("Done - saved to draft_content.txt")