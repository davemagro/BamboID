import os
import pandas as pd

dataset_path = r"C:\Users\user\Desktop\data\organized-copy"
rows = []

for location in os.listdir(dataset_path):
    location_path = os.path.join(dataset_path, location)
    if not os.path.isdir(location_path):
        continue
    for species in os.listdir(location_path):
        species_path = os.path.join(location_path, species)
        if not os.path.isdir(species_path):
            continue
        images = [
            f for f in os.listdir(species_path)
            if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))
        ]
        rows.append({
            "location": location,
            "species": species,
            "image_count": len(images)
        })

df = pd.DataFrame(rows)

# Count species per location and locations per species
species_per_location = df.groupby("location")["species"].nunique()
locations_per_species = df.groupby("species")["location"].nunique()

# Create mappings for sorting
location_order = species_per_location.sort_values(ascending=False).index
species_order = locations_per_species.sort_values(ascending=False).index

print("\n" + "="*80)
print("DATASET OVERVIEW")
print("="*80)

print("\nPer Location + Species (ordered by most species per location)")
df_sorted_by_location = df.set_index('location').loc[location_order].reset_index()
print(df_sorted_by_location)

print("\n" + "-"*80)
print("\nPer Species + Location (ordered by most locations per species)")
df_sorted_by_species = df.set_index('species').loc[species_order].reset_index()
print(df_sorted_by_species[["species", "location", "image_count"]])

print("\n" + "="*80)
print("SUMMARY STATISTICS")
print("="*80)

print("\nImages per species:")
images_per_species = df.groupby("species")["image_count"].sum().sort_values(ascending=False)
print(images_per_species)

print("\nImages per location:")
images_per_location = df.groupby("location")["image_count"].sum().sort_values(ascending=False)
print(images_per_location)

print("\nLocations per species:")
print(locations_per_species.sort_values(ascending=False))

print("\nLocations per species stats:")
print(f"Average: {round(locations_per_species.mean(), 2)}")
print(f"Mode:    {locations_per_species.mode().tolist()}")

print("\n" + "="*80)
print("OVERALL STATISTICS")
print("="*80)
print(f"\nTotal images:        {df['image_count'].sum():,}")
print(f"Total species:       {df['species'].nunique()}")
print(f"Total locations:     {df['location'].nunique()}")
print(f"\nMin per species:     {images_per_species.min():,}")
print(f"Max per species:     {images_per_species.max():,}")
print(f"Average per species: {images_per_species.mean():.1f}")

# Export to JSON for the web viewer
# output_path = os.path.join(os.path.dirname(dataset_path), "dataset.json")
output_path = os.path.join(".", "dataset.json")
df.to_json(output_path, orient='records', indent=2)
print(f"\n✓ Data exported to: {output_path}")
print("  Load this file in the dataset viewer HTML")
