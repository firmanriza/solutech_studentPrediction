import sqlite3
import bcrypt
import os

# Database file is in the same directory as this script
DATABASE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'users.db')

def get_db_connection():
    conn = sqlite3.connect(DATABASE_FILE)
    conn.row_factory = sqlite3.Row # This allows us to access columns by name
    return conn

def create_tables():
    conn = get_db_connection()
    cursor = conn.cursor()

    # Create users table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            role TEXT NOT NULL,
            is_approved INTEGER NOT NULL DEFAULT 0,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')

    # Create dosen_assignments table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS dosen_assignments (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            course_name TEXT NOT NULL,
            class_name TEXT NOT NULL,
            FOREIGN KEY (user_id) REFERENCES users(id)
        )
    ''')

    # Create students table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS students (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            nim TEXT UNIQUE NOT NULL,
            name TEXT NOT NULL,
            class_name TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    conn.commit()
    conn.close()

def add_user(username, password, role, is_approved=0):
    conn = get_db_connection()
    cursor = conn.cursor()
    hashed_password = bcrypt.hashpw(password.encode('utf-8'), bcrypt.gensalt()).decode('utf-8')
    try:
        cursor.execute("INSERT INTO users (username, password_hash, role, is_approved) VALUES (?, ?, ?, ?)",
                       (username, hashed_password, role, is_approved))
        conn.commit()
        return True, "User added successfully."
    except sqlite3.IntegrityError:
        return False, "Username already exists."
    finally:
        conn.close()

def get_user(username):
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM users WHERE username = ?", (username,))
    user = cursor.fetchone()
    conn.close()
    return user

def check_password(hashed_password, user_password):
    return bcrypt.checkpw(user_password.encode('utf-8'), hashed_password.encode('utf-8'))

def get_all_dosen():
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM users WHERE role = 'dosen'")
    dosen_users = cursor.fetchall()
    conn.close()
    return dosen_users

def update_dosen_approval(user_id, is_approved):
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("UPDATE users SET is_approved = ? WHERE id = ?", (is_approved, user_id))
    conn.commit()
    conn.close()

def add_dosen_assignment(user_id, course_name, class_name):
    conn = get_db_connection()
    cursor = conn.cursor()
    try:
        cursor.execute("INSERT INTO dosen_assignments (user_id, course_name, class_name) VALUES (?, ?, ?)",
                       (user_id, course_name, class_name))
        conn.commit()
        return True, "Assignment added successfully."
    except sqlite3.IntegrityError:
        return False, "Assignment already exists for this Dosen."
    finally:
        conn.close()

def get_dosen_assignments(user_id):
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT course_name, class_name FROM dosen_assignments WHERE user_id = ?", (user_id,))
    assignments = cursor.fetchall()
    conn.close()
    return assignments

def delete_dosen_assignment(assignment_id):
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM dosen_assignments WHERE id = ?", (assignment_id,))
    conn.commit()
    conn.close()

def get_all_assignments_for_dosen(user_id):
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT id, course_name, class_name FROM dosen_assignments WHERE user_id = ?", (user_id,))
    assignments = cursor.fetchall()
    conn.close()
    return assignments

def delete_user(user_id):
    conn = get_db_connection()
    cursor = conn.cursor()
    # First, delete associated assignments
    cursor.execute("DELETE FROM dosen_assignments WHERE user_id = ?", (user_id,))
    # Then delete the user
    cursor.execute("DELETE FROM users WHERE id = ?", (user_id,))
    conn.commit()
    conn.close()

# Student management functions
def add_student(nim, name, class_name):
    conn = get_db_connection()
    cursor = conn.cursor()
    try:
        cursor.execute("INSERT INTO students (nim, name, class_name) VALUES (?, ?, ?)",
                       (nim, name, class_name))
        conn.commit()
        return True, "Student added successfully."
    except sqlite3.IntegrityError:
        return False, "NIM already exists."
    finally:
        conn.close()

def get_students_by_class(class_name):
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM students WHERE class_name = ? ORDER BY name", (class_name,))
    students = cursor.fetchall()
    conn.close()
    return students

def search_students(query, class_name=None):
    conn = get_db_connection()
    cursor = conn.cursor()

    if class_name:
        cursor.execute("""
            SELECT * FROM students
            WHERE (name LIKE ? OR nim LIKE ?) AND class_name = ?
            ORDER BY name
        """, (f'%{query}%', f'%{query}%', class_name))
    else:
        cursor.execute("""
            SELECT * FROM students
            WHERE name LIKE ? OR nim LIKE ?
            ORDER BY name
        """, (f'%{query}%', f'%{query}%'))

    students = cursor.fetchall()
    conn.close()
    return students

def get_all_students():
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM students ORDER BY class_name, name")
    students = cursor.fetchall()
    conn.close()
    return students

def generate_sample_students():
    """Generate sample students for all classes"""
    import random

    # Indonesian names (first names)
    first_names = [
        "Ahmad", "Budi", "Citra", "Dian", "Eko", "Fajar", "Gita", "Hadi", "Indah", "Joko",
        "Kartika", "Lestari", "Maya", "Nanda", "Oka", "Putri", "Rama", "Sari", "Tono", "Umi",
        "Vera", "Wawan", "Xena", "Yoga", "Zara", "Adi", "Bella", "Candra", "Dewi", "Eka",
        "Fani", "Galih", "Hana", "Irfan", "Jasmine", "Krisna", "Lina", "Mira", "Nova", "Omar"
    ]

    # Indonesian names (last names)
    last_names = [
        "Wijaya", "Susanto", "Pratama", "Saputra", "Kusuma", "Hartono", "Wulandari", "Setiawan",
        "Nugroho", "Lestari", "Santoso", "Purnama", "Rahayu", "Suryadi", "Kurniawan", "Widiastuti",
        "Mahendra", "Sari", "Yulianti", "Gunawan", "Permana", "Hidayat", "Utami", "Siregar",
        "Simanjuntak", "Nasution", "Tambunan", "Sitorus", "Manullang", "Sinaga"
    ]

    # Generate classes
    classes = []
    for batch in ['46', '47', '48']:
        for class_num in range(1, 11):
            classes.append(f'SI-{batch}-{class_num:02d}')

    students_added = 0

    for class_name in classes:
        # Check if students already exist for this class
        existing_students = get_students_by_class(class_name)
        if existing_students:
            continue  # Skip if students already exist

        # Generate 20 students per class
        for i in range(20):
            # Generate NIM: 11 + batch + class_num + student_number (2 digits)
            batch_num = class_name.split('-')[1]  # 46, 47, or 48
            class_num = class_name.split('-')[2]  # 01-10
            student_num = f"{i+1:02d}"
            nim = f"11{batch_num}{class_num}{student_num}"

            # Generate random name
            first_name = random.choice(first_names)
            last_name = random.choice(last_names)
            full_name = f"{first_name} {last_name}"

            success, message = add_student(nim, full_name, class_name)
            if success:
                students_added += 1
            else:
                print(f"Failed to add student {nim}: {message}")

    return students_added

# Initialize database and create tables when this module is imported
create_tables()

# Add a default admin user if one does not exist
if __name__ == '__main__':
    create_tables()
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM users WHERE role = 'admin'")
    admin_exists = cursor.fetchone()
    conn.close()
    
    if not admin_exists:
        success, message = add_user('admin', 'adminpass', 'admin', is_approved=1)
        if success:
            print("Default admin user created: username='admin', password='adminpass'")
        else:
            print("Failed to create default admin user:", message)
