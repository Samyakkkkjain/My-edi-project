
from app import app, init_db, get_db_connection, DATABASE

# Make sure database table exists
init_db()

# Send a test registration directly to Flask
with app.test_client() as client:

    response = client.post("/register", data={
        "name": "Test Student",
        "prn": "12612099",
        "email": "test.12612099@vit.edu",
        "event_id": "EVT-2026"
    })

    print("Response status:", response.status_code)

# Check database records
connection = get_db_connection()

students = connection.execute(
    "SELECT * FROM registrations"
).fetchall()

print("\nDATABASE LOCATION:", DATABASE)
print("TOTAL REGISTRATIONS:", len(students))

for student in students:
    print(dict(student))

connection.close()
