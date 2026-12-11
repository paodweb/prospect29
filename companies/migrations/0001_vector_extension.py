from django.db import migrations


def create_extension(apps, schema_editor):
    # pgvector n'existe que sous PostgreSQL ; on ignore ailleurs (tests en SQLite)
    if schema_editor.connection.vendor == "postgresql":
        schema_editor.execute("CREATE EXTENSION IF NOT EXISTS vector")


class Migration(migrations.Migration):
    initial = True
    dependencies = []
    operations = [migrations.RunPython(create_extension, migrations.RunPython.noop)]
