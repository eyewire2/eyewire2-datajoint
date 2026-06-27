import csv
import os


def get_gspread_client(credentials_path: str = None):
    """
    Return an authenticated gspread client.

    Default (credentials_path=None): OAuth2 user flow via gspread.oauth().
      Credentials JSON must be at ~/.config/gspread/credentials.json.
      On first call, opens a browser for login; token cached automatically.

    If credentials_path points to a service-account JSON file, uses that instead.
    """
    import gspread

    if credentials_path is not None:
        return gspread.service_account(filename=credentials_path)

    return gspread.oauth()


def download_sheet_as_csv(gc, url_or_key: str, save_path: str, sheet_name: str = None):
    """
    Download a Google Sheet worksheet and write it as a CSV file.

    Args:
        gc: Authenticated gspread client (from get_gspread_client).
        url_or_key: Full Google Sheets URL or spreadsheet key.
        save_path: Local path to write the CSV (creates parent dirs if needed).
        sheet_name: Worksheet name; None uses the first worksheet.
    """
    spreadsheet = gc.open_by_url(url_or_key) if url_or_key.startswith('http') else gc.open_by_key(url_or_key)

    worksheet = spreadsheet.worksheet(sheet_name) if sheet_name else spreadsheet.sheet1

    all_values = worksheet.get_all_values()

    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)

    with open(save_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerows(all_values)

    print(f"Downloaded sheet '{worksheet.title}' → {save_path} ({len(all_values) - 1} data rows)")
