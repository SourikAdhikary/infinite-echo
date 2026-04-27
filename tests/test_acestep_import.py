import sys
sys.path.insert(0, "/Users/sourik/Projects/ACE-Step-1.5")

try:
    import acestep
    print("ACE-Step imported successfully")
    print(f"Module path: {acestep.__file__}")
except Exception as e:
    print(f"Import failed: {e}")
    import traceback
    traceback.print_exc()
