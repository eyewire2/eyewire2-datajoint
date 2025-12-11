import pandas as pd

EW_TO_NAME = {
    "2o": "Bursty suppressed by contrast",
    "1ws": "M1",
    #"1ws": "ON sustained - subtype unknown",
    "2an": "F-mini-OFF",
    "63": "F-mini-ON",
    "5si": "HD1",
    "5so": "HD2",
    "51": "Local edge detector",
    "9w": "M2",
    "91": "M6",
    "5to": "EW5to",
    "2aw": "OFF h/v OS - a/symmetric",
    "2i": "OFF medium sustained",
    "1wt": "OFF sustained alpha",
    "1no": "OFF sustained EW1no",
    "3o": "OFF sustained EW3o",
    "4ow": "OFF transient alpha",
    "4on": "OFF transient medium RF",
    "4i": "OFF transient small RF",
    "8w": "ON alpha",
    "3i": "ON bursty",
    "73": "ON delayed",
    "7iv,r,d": "ON DS sustained - direction unknown",
    "7iv": "ON DS sustained - dorsonasal",
    "7ir": "ON DS sustained - temporal",
    "7id": "ON DS sustained - ventral",
    "7o": "ON DS transient - temporal",
    "1ni": "ON small OFF large",
    "6t": "ON transient EW6t",
    "6sw": "ON transient medium RF",
    "6sn": "ON transient small RF",
    "37": "ON-OFF DS - direction unknown",
    "37v": "ON-OFF DS - dorsal",
    "37c": "ON-OFF DS - nasal",
    "37r": "ON-OFF DS - temporal",
    "37d": "ON-OFF DS - ventral",
    "9n": "PixON",
    "27": "Sustained suppressed-by-contrast no surround EW27",
    "28": "Sustained suppressed-by-contrast strong surround EW28",
    "5ti": "UHD",
    "25": "EW25",
    "915": "EW915",
    "85": "EW85",
    '82n': "EW82",
    '82wi': "EW82",
    '82wo': "EW82",
}


# Check for double mappings in df_mapper
def check_double_mappings(df_mapper):
    issues = []

    # Collect all name columns (excluding Cell type name)
    name_columns = ['Helmstaeder name', 'EW1 name']

    # Check: Same name maps to multiple different Cell type names
    name_to_celltypes = {}

    for col in name_columns:
        for idx, row in df_mapper[df_mapper[col].notnull()].iterrows():
            name = row[col]
            celltype = row['Cell type name']

            if name not in name_to_celltypes:
                name_to_celltypes[name] = set()
            name_to_celltypes[name].add(celltype)

    # Report any names that map to multiple Cell type names
    for name, celltypes in name_to_celltypes.items():
        if len(celltypes) > 1:
            issues.append(f"'{name}' maps to multiple Cell type names: {list(celltypes)}")

    return issues


def verify_no_double_mappings(df_mapper):
    # Run the check
    mapping_issues = check_double_mappings(df_mapper)

    if mapping_issues:
        print("⚠️  WARNING: Double mapping issues found:")
        for issue in mapping_issues:
            print(f"  - {issue}")
        print("\nPlease resolve these issues in df_mapper before proceeding.")
    else:
        print("✓ No double mapping issues found. Safe to proceed with merge.")


def clean_labels(df, file_path_mapper, celltype_col='celltype'):
    df_mapper = pd.read_csv(
        file_path_mapper,
        dtype=str
    )

    cell_type_names = set(df_mapper['Cell type name'].unique())
    helmsteader_names = set(df_mapper['Helmstaeder name'].unique())
    # ew1_names = set(df_mapper['EW1 name'].unique())
    other_names = set(df_mapper['Other names'].unique())

    df[f'{celltype_col}_merged'] = df[celltype_col]

    for i, row in df[df.celltype.notnull()].iterrows():
        if row[celltype_col] in EW_TO_NAME.keys():
            df.at[i, 'celltype_merged'] = EW_TO_NAME[row[celltype_col]]
        elif row[celltype_col] in cell_type_names:
            continue
        elif row[celltype_col] in helmsteader_names:
            mapped_type = df_mapper[df_mapper['Helmstaeder name'] == row[celltype_col]]['Cell type name'].iloc[0]
            df.at[i, 'celltype_merged'] = mapped_type
        elif row[celltype_col] in other_names:
            print(row[celltype_col])

    for suffix in [' - nasal', ' - dorsal', ' - temporal', ' - ventral',' - direction unknown', ' - dorsonasal']:
        df['celltype_merged'] = df['celltype_merged'].str.replace(suffix, '', regex=False)