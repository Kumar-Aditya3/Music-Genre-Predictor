import requests
import json

r = requests.get('https://zenodo.org/api/records/400516')
data = r.json()
print("API Keys:", list(data.keys()))
if 'files' in data:
    print("Files type:", type(data['files']))
    if isinstance(data['files'], list) and len(data['files']) > 0:
        print("First file:", json.dumps(data['files'][0], indent=2)[:500])
    elif isinstance(data['files'], dict) and len(data['files']) > 0:
        first_key = list(data['files'].keys())[0]
        print(f"First file key: {first_key}")
        print("First file:", json.dumps(data['files'][first_key], indent=2)[:500])
