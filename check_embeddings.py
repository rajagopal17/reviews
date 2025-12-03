import pickle

# Load and inspect the embeddings.pkl file
with open('embeddings.pkl', 'rb') as f:
    data = pickle.load(f)

print("Type of data:", type(data))
print("\nData structure:")

if isinstance(data, dict):
    print("Keys:", data.keys())
    for key in data.keys():
        print(f"\n{key}:")
        print(f"  Type: {type(data[key])}")
        if isinstance(data[key], (list, tuple)):
            print(f"  Length: {len(data[key])}")
            if len(data[key]) > 0:
                print(f"  First item type: {type(data[key][0])}")
                print(f"  First item: {data[key][0]}")
elif isinstance(data, (list, tuple)):
    print(f"Length: {len(data)}")
    if len(data) > 0:
        print(f"First item type: {type(data[0])}")
        print(f"First item: {data[0]}")
else:
    print(data)
