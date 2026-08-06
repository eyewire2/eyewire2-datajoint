import csv
import os


def get_gspread_client(credentials_path: str = None, local_browser: bool = True):
    """
    Return an authenticated gspread client.

    Default (credentials_path=None): OAuth2 user flow via gspread.oauth().
      Credentials JSON must be at ~/.config/gspread/credentials.json.
      Token is cached automatically after the first login.

    Args:
        credentials_path: Path to a service-account JSON file. If given, uses
            service-account auth instead of OAuth2 (no browser needed).
        local_browser: If True (default), opens a local browser window for OAuth2
            (works on a local machine). If False, prints a URL to the cell output
            instead — paste it into your local browser, authorize, then paste the
            confirmation code back. Use False when running over SSH.
    """
    import gspread
    import gspread.auth

    if credentials_path is not None:
        return gspread.service_account(filename=credentials_path)

    if local_browser:
        return gspread.oauth()

    # SSH: run_local_server with open_browser=False prints the auth URL and waits
    # for the OAuth callback on localhost:8085. Forward that port before calling:
    #   ssh -L 8085:localhost:8085 <your-server>
    _OAUTH_PORT = 8085

    def _ssh_flow(client_config, scopes):
        from google_auth_oauthlib.flow import InstalledAppFlow
        flow = InstalledAppFlow.from_client_config(client_config, scopes=scopes)
        return flow.run_local_server(port=_OAUTH_PORT, open_browser=False)

    return gspread.oauth(flow=_ssh_flow)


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
