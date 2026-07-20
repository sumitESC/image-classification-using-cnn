import sqlite3
import os

def migrate():
    db_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'database')
    db_path = os.path.join(db_dir, 'predictions.db')
    
    if not os.path.exists(db_path):
        print(f"Database not found at {db_path}. No migration needed.")
        return

    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    # Check existing columns
    cursor.execute("PRAGMA table_info(predictions)")
    columns = [col[1] for col in cursor.fetchall()]
    
    new_columns = {
        'resolution': 'TEXT',
        'filesize_kb': 'REAL',
        'brightness': 'REAL',
        'sharpness': 'REAL',
        'dominant_color': 'TEXT'
    }
    
    for col_name, col_type in new_columns.items():
        if col_name not in columns:
            print(f"Adding column {col_name} ({col_type})...")
            try:
                cursor.execute(f"ALTER TABLE predictions ADD COLUMN {col_name} {col_type}")
                print(f"  [OK] Added {col_name}")
            except Exception as e:
                print(f"  [!!] Failed to add {col_name}: {e}")
        else:
            print(f"Column {col_name} already exists. Skipping.")
            
    conn.commit()
    conn.close()
    print("Migration complete!")

if __name__ == '__main__':
    migrate()
