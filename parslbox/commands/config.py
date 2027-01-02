"""
ParslBox Configuration Command

Provides interactive config file creation with curated system/app selections.
Renamed from 'init' to 'config' for better clarity.
"""

import typer
from pathlib import Path
from typing import Optional, List
import os
from datetime import datetime

from parslbox.utils.config_generator import ConfigGenerator, get_builtin_apps
from parslbox.system_configs.loader import get_available_systems
from parslbox.system_configs.local import LOCAL_PROFILE
from parslbox.utils import path_utils
from parslbox.database import database

app = typer.Typer(invoke_without_command=True)

_SYSTEM_MENU_ORDER = (
    LOCAL_PROFILE,
    "aurora-gpu", "aurora-tile", "polaris", "sophia", "crux",
    "lcrc-swing", "lcrc-improv",
    "perlmutter-gpu", "perlmutter-cpu", "perlmutter-gpu-simple", "perlmutter-cpu-simple",
    "kestrel-cpu", "kestrel-cpu-simple", "kestrel-gpu",
    "pinnacles-cenvalarc",
    "delta-gpu", "delta-h200", "delta-cpu",
    "anvil-gpu", "anvil-ai", "anvil-cpu",
    "bridges2-h100", "bridges2-v100", "bridges2-cpu",
    "expanse-gpu", "expanse-cpu", "midway3-gpu", "midway3-cpu",
)


def config_setup(
    path: Optional[str] = None,
    systems: Optional[List[str]] = None,
    apps: Optional[List[str]] = None,
    interactive: bool = False,
    force: bool = False,
) -> dict:
    """
    Core configuration setup logic - used by both CLI and API.

    Args:
        path: Where to create config:
              - None: Use PBX_CONFIG_PATH if set, else default home (CLI prompts if interactive)
              - ".": Current directory
              - "~" or "home": Default home directory (~/.parslbox)
              - Custom path: Specified directory
        systems: List of system names to include
                 None = error in API mode, prompt in CLI mode
        apps: List of app names to include (empty list = python only)
              None = prompt in CLI mode, default ['python'] otherwise
        force: Non-interactive only. Rename an existing config to
              '<name>.backup.<timestamp>' instead of raising FileExistsError.
              Never touches the database -- an existing one is kept as is.
        interactive: True only from the `pbx config` CLI callback. Drives the
              prompts; every other caller leaves it False and must pass
              path/systems/apps. Passed explicitly rather than held in module
              state so a CLI call and an API call in the same process (the
              test suite, a long-lived MCP server) cannot change each other's
              behaviour.

    Returns:
        dict: {
            "config_path": str,
            "db_path": str,                 # always populated (either PBX_DB_PATH or home default)
            "db_from_env": bool,            # True if the DB path came from PBX_DB_PATH
            "config_env_var": dict or None, # {PBX_CONFIG_PATH: value} when config is non-default
            "systems_selected": List[str],
            "apps_selected": List[str],
            "backed_up": str or None,       # filename the old config was renamed to
        }

    Raises:
        FileExistsError: If config file exists (API mode only - CLI prompts)
        ValueError: If invalid systems/apps provided
        RuntimeError: If required parameter is None in API mode
    """
    # Validate API mode has all required parameters
    if not interactive:
        if path is None:
            raise RuntimeError("API mode requires 'path' parameter")
        if systems is None:
            raise RuntimeError("API mode requires 'systems' parameter")

    # Validate names before anything is written or renamed: with force=True
    # Step 2 moves the old config aside, and a bad name found afterwards
    # would leave the caller with no config at all.
    if systems is not None:
        if not systems:
            raise ValueError("At least one system must be selected")
        available = get_available_systems()
        invalid = [s for s in systems if s not in available]
        if invalid:
            raise ValueError(f"Invalid system(s): {invalid}. Available: {available}")
    if apps:
        available_apps = get_builtin_apps()
        invalid = [a for a in apps if a not in available_apps]
        if invalid:
            raise ValueError(f"Invalid app(s): {invalid}. Available: {available_apps}")

    # Step 1: Determine config path
    config_path = _determine_config_path(path, interactive)

    # Step 2: Handle existing config
    backed_up = _handle_existing_config(config_path, interactive, force)

    # Step 3: Select systems
    if systems is None:
        systems = _select_systems(interactive)

    # Step 4: Select apps
    if apps is None:
        apps = _select_apps(interactive) if interactive else []

    # If no apps selected, default to python only
    if not apps:
        apps = ["python"]
        if interactive:
            typer.secho("\nNo apps selected. Defaulting to 'python' app.", fg=typer.colors.YELLOW)

    # Step 5: Generate config
    generator = ConfigGenerator(systems, apps)
    config_content = generator.generate()

    # Step 6: Write config file
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(config_content)

    # Step 7: Initialize the database. PBX_DB_PATH env var (if set) takes
    # priority — env always wins. Otherwise, use the home default.
    db_path, db_from_env = _initialize_database()

    # Step 8: Config env var (only when config is in a non-default location).
    # PBX_DB_PATH is NOT recommended here — it's user-choice for per-project
    # isolation and is covered by the always-printed database-instructions block.
    config_env_var = _config_env_var(config_path.parent)

    return {
        "config_path": str(config_path),
        "db_path": str(db_path),
        "db_from_env": db_from_env,
        "config_env_var": config_env_var,
        "systems_selected": systems,
        "apps_selected": apps,
        "backed_up": backed_up,
    }


@app.callback()
def config(
    path: Optional[str] = typer.Argument(
        None,
        help="Where to create config: '.' (current), '~' (home), or custom path. Defaults to PBX_CONFIG_PATH or home."
    ),
):
    """
    Create or reconfigure ParslBox configuration.
    
    Creates a curated config.yaml based on your system and app selections.
    
    Examples:
      pbx config           # Use PBX_CONFIG_PATH or default home
      pbx config ~         # Force default home directory
      pbx config .         # Current directory
      pbx config /custom   # Custom path
    """
    try:
        result = config_setup(
            path=path,
            systems=None,  # Prompt in CLI
            apps=None,     # Prompt in CLI
            interactive=True,
        )

        # ---- Summary ----
        typer.secho("\n" + "="*70, fg=typer.colors.GREEN)
        typer.secho("✓ Configuration created successfully!", fg=typer.colors.GREEN, bold=True)
        typer.secho("="*70, fg=typer.colors.GREEN)

        typer.secho(f"\n  Config file: {result['config_path']}", fg=typer.colors.CYAN)

        db_annotation = " (from PBX_DB_PATH)" if result.get('db_from_env') else ""
        typer.secho(f"  Database:    {result['db_path']}{db_annotation}", fg=typer.colors.CYAN)

        typer.secho(f"\n  Systems: {', '.join(result['systems_selected'])}", fg=typer.colors.YELLOW)
        typer.secho(f"  Apps:    {', '.join(result['apps_selected'])}", fg=typer.colors.YELLOW)

        # ---- Config env var (only when config is non-default) ----
        if result.get('config_env_var'):
            typer.secho("\n" + "-"*70, fg=typer.colors.YELLOW)
            typer.secho("⚠  Config env var required (custom config path)", fg=typer.colors.YELLOW, bold=True)
            typer.secho("-"*70, fg=typer.colors.YELLOW)
            typer.secho("\nCopy-paste into THIS shell before running any pbx command:\n", dim=True)
            for var, val in result['config_env_var'].items():
                typer.secho(f"  export {var}={val}", fg=typer.colors.MAGENTA)
            typer.secho(
                "\nFor future sessions, re-run the export each time or add it "
                "to your shell profile\n(~/.bashrc, ~/.zshrc, ...) for persistence.",
                dim=True,
            )

        # ---- Database instructions (ALWAYS printed) ----
        typer.secho("\n" + "-"*70, fg=typer.colors.YELLOW)
        typer.secho("Database location", fg=typer.colors.YELLOW, bold=True)
        typer.secho("-"*70, fg=typer.colors.YELLOW)
        if result.get('db_from_env'):
            typer.secho(
                f"\nUsing PBX_DB_PATH override: {result['db_path']}",
                fg=typer.colors.CYAN,
            )
            typer.secho(
                "\nEnv vars must be re-exported per shell session (or added to your\n"
                "shell profile for persistence). To switch back to the home default,\n"
                "run: unset PBX_DB_PATH",
                dim=True,
            )
        else:
            typer.secho(
                f"\nDefault DB (no PBX_DB_PATH set): {result['db_path']}",
                fg=typer.colors.CYAN,
            )
            typer.secho(
                "\nAll jobs from all your workflows land in this shared DB unless you\n"
                "set PBX_DB_PATH to isolate a project. Three accepted forms (the\n"
                "value must be an absolute path):\n",
                dim=True,
            )
            typer.secho(
                '  export PBX_DB_PATH=$(pwd)                       '
                '# current dir  → <dir>/job_database_pbx.db',
                fg=typer.colors.MAGENTA,
            )
            typer.secho(
                '  export PBX_DB_PATH=/path/to/project/dir         '
                '# any dir      → <dir>/job_database_pbx.db',
                fg=typer.colors.MAGENTA,
            )
            typer.secho(
                '  export PBX_DB_PATH=/path/to/project/mydb.db     '
                '# explicit .db file name (must end in .db)',
                fg=typer.colors.MAGENTA,
            )
            typer.secho(
                "\nLike PBX_CONFIG_PATH, re-export per shell session or add to your\n"
                "shell profile for persistence.",
                dim=True,
            )

        # ---- Next steps ----
        typer.secho("\n" + "-"*70)
        typer.secho("Next steps:", bold=True)
        typer.secho("-"*70)
        typer.secho("  1. Edit config to add executable paths and environment setup")
        typer.secho("  2. Run 'pbx add' to add jobs to the database")
        typer.secho("  3. Run 'pbx run' to execute your workflow")
        typer.secho("")

    except (FileExistsError, ValueError, RuntimeError) as e:
        typer.secho(f"\n❌ Error: {e}", fg=typer.colors.RED)
        raise typer.Exit(code=1)


# ============================================================================
# Helper Functions
# ============================================================================

def _determine_config_path(path: Optional[str], interactive: bool = False) -> Path:
    """
    Determine and normalize config path.
    
    Priority:
    1. If path is provided: use it
    2. If PBX_CONFIG_PATH env var is set: use it
    3. Default to ~/.parslbox
    """
    if path is None:
        # Check for PBX_CONFIG_PATH environment variable
        env_path = os.getenv("PBX_CONFIG_PATH")
        
        if env_path:
            # Use environment variable
            config_dir = Path(env_path).expanduser().resolve()
            if interactive:
                typer.secho(f"\n✓ Using PBX_CONFIG_PATH: {config_dir}", fg=typer.colors.CYAN)
        elif interactive:
            # Prompt user
            typer.secho("\nWhere should the config be created?", bold=True)
            typer.echo("  1. Current directory (.)")
            typer.echo("  2. Home directory (~/.parslbox) [Default, recommended for first-time setup]")
            typer.echo("  3. Custom path")
            typer.secho(
                "\nTip: For your first install, pick option 2. It requires no env-var setup\n"
                "and lets all pbx commands work out of the box. Options 1 and 3 place the\n"
                "config in a non-default location and require you to `export PBX_CONFIG_PATH`\n"
                "in every shell where you run pbx.",
                dim=True,
            )

            choice = typer.prompt("\nChoice", type=int, default=2)
            
            if choice == 1:
                path = "."
            elif choice == 2:
                path = "~"
            elif choice == 3:
                path = typer.prompt("Enter custom path")
            else:
                typer.secho("Invalid choice. Using default (home directory).", fg=typer.colors.YELLOW)
                path = "~"
            
            # Fall through to path normalization below
            config_dir = None  # Will be set below
        else:
            # API mode with no path and no env var - use default
            config_dir = Path.home() / ".parslbox"
    
    # Normalize path if it was provided or set by prompt
    if path is not None:
        if path in ["~", "home"]:
            config_dir = Path.home() / ".parslbox"
        elif path in [".", "./"]:
            config_dir = Path.cwd()
        else:
            config_dir = Path(path).expanduser().resolve()
    
    config_path = config_dir / "config.yaml"
    
    if interactive and path is not None:
        typer.secho(f"\n✓ Config will be created at: {config_path}", fg=typer.colors.CYAN)
    
    return config_path


def _handle_existing_config(
    config_path: Path, interactive: bool = False, force: bool = False
) -> Optional[str]:
    """Handle existing config file - prompt to keep/delete in CLI, error in API.

    Returns the filename the old config was renamed to, or None if nothing
    was renamed.
    """
    if not config_path.exists():
        return None

    if not interactive:
        if not force:
            raise FileExistsError(f"Config file already exists: {config_path}")
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_path = config_path.parent / f"{config_path.name}.backup.{timestamp}"
        suffix = 1
        while backup_path.exists():
            backup_path = config_path.parent / f"{config_path.name}.backup.{timestamp}.{suffix}"
            suffix += 1
        config_path.rename(backup_path)
        return backup_path.name
    
    typer.secho(f"\n⚠  Config file already exists at: {config_path}", fg=typer.colors.YELLOW, bold=True)
    typer.echo("\nWhat would you like to do?")
    typer.echo("  1. Keep old config (rename it)")
    typer.echo("  2. Delete old config")
    
    choice = typer.prompt("Choice", type=int, default=1)
    
    if choice == 1:
        # Prompt for backup name
        backup_name = _prompt_for_backup_name(config_path)
        backup_path = config_path.parent / backup_name
        
        # Validate backup doesn't exist
        while backup_path.exists():
            typer.secho(f"\n❌ Error: '{backup_name}' already exists.", fg=typer.colors.RED)
            backup_name = _prompt_for_backup_name(config_path)
            backup_path = config_path.parent / backup_name
        
        config_path.rename(backup_path)
        typer.secho(f"✓ Renamed old config to: {backup_name}", fg=typer.colors.GREEN)
        return backup_name
    
    elif choice == 2:
        config_path.unlink()
        typer.secho("✓ Deleted old config", fg=typer.colors.GREEN)
        return None
    
    else:
        typer.secho("Invalid choice. Aborting.", fg=typer.colors.RED)
        raise typer.Exit(code=1)


def _prompt_for_backup_name(original_path: Path) -> str:
    """Prompt for backup filename with suggested default."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    default_name = f"{original_path.name}.backup.{timestamp}"
    
    backup_name = typer.prompt(
        "\nEnter new name for the old config file",
        default=default_name
    )
    
    return backup_name


def _initialize_database() -> tuple[Path, bool]:
    """Initialize the pbx database. Idempotent — no-op if it already exists.

    Env vars always win: if PBX_DB_PATH is set (before `pbx config` runs),
    use it. Otherwise use the home default (~/.parslbox/job_database_pbx.db).

    Returns:
        (db_path, from_env) — db_path is where the DB now lives;
        from_env is True when PBX_DB_PATH was set at invocation time.
    """
    from_env = os.getenv("PBX_DB_PATH") is not None
    db_path = path_utils.get_db_path()   # handles the three PBX_DB_PATH forms
    db_path.parent.mkdir(parents=True, exist_ok=True)
    database.initialize_database(db_path)
    return db_path, from_env


def _config_env_var(config_dir: Path) -> Optional[dict]:
    """Return {PBX_CONFIG_PATH: value} when config lives outside the home default,
    else None. PBX_DB_PATH is not returned here — DB location is a separate
    user-choice concern surfaced by the always-printed database-instructions block.
    """
    default_config_dir = Path.home() / ".parslbox"
    if config_dir.resolve() == default_config_dir.resolve():
        return None
    return {"PBX_CONFIG_PATH": str(config_dir)}


def _select_systems(interactive: bool = False) -> List[str]:
    """Interactive system selection."""
    if not interactive:
        raise RuntimeError("Cannot prompt for systems in API mode")
    
    available_systems = get_available_systems()
    ordered = [name for name in _SYSTEM_MENU_ORDER if name in available_systems]
    ordered.extend(name for name in available_systems if name not in _SYSTEM_MENU_ORDER)

    typer.secho("\nAvailable systems:", bold=True)
    for i, sys_name in enumerate(ordered, 1):
        label = f"{sys_name} (your laptop or home workstation)" if sys_name == LOCAL_PROFILE else sys_name
        typer.echo(f"  {i}. {label}")
    
    while True:
        try:
            input_str = typer.prompt("\nSelect systems (e.g., 1 3 5 or 'all')")
            selected = _parse_selection(input_str, ordered)
            
            if not selected:
                typer.secho("Error: At least one system must be selected.", fg=typer.colors.RED)
                continue
            
            typer.secho(f"✓ Selected: {', '.join(selected)}", fg=typer.colors.GREEN)
            return selected
            
        except ValueError as e:
            typer.secho(f"Error: {e}", fg=typer.colors.RED)
            continue


def _select_apps(interactive: bool = False) -> List[str]:
    """Interactive app selection."""
    if not interactive:
        raise RuntimeError("Cannot prompt for apps in API mode")
    
    available_apps = get_builtin_apps()
    
    typer.secho("\nAvailable applications:", bold=True)
    for i, app_name in enumerate(available_apps, 1):
        typer.echo(f"  {i}. {app_name}")
    
    while True:
        try:
            input_str = typer.prompt(
                "\nSelect applications (e.g., 1 2, 'all', or Enter to skip)",
                default=""
            )
            
            if not input_str.strip():
                # Empty selection - will default to python later
                return []
            
            selected = _parse_selection(input_str, available_apps)
            typer.secho(f"✓ Selected: {', '.join(selected)}", fg=typer.colors.GREEN)
            return selected
            
        except ValueError as e:
            typer.secho(f"Error: {e}", fg=typer.colors.RED)
            continue


def _parse_selection(input_str: str, options: List[str]) -> List[str]:
    """Parse space-separated or comma-separated input and return selected items."""
    try:
        # Handle "all" keyword
        if input_str.strip().lower() == "all":
            return list(options)

        # First try to split by whitespace (space, tab, etc.)
        # This handles: "1 3 5", "1  3   5", "1\t3\t5"
        parts = input_str.split()
        
        # If no spaces found, try comma separation
        # This handles: "1,3,5", "1, 3, 5"
        if len(parts) == 1 and ',' in input_str:
            parts = [x.strip() for x in input_str.split(',') if x.strip()]
        
        if not parts:
            return []
        
        indices = [int(x) - 1 for x in parts]
        
        # Validate all indices
        invalid = [i+1 for i in indices if i < 0 or i >= len(options)]
        if invalid:
            raise ValueError(f"Invalid selection(s): {invalid}. Valid range: 1-{len(options)}")
        
        # Return selected items (preserve order, remove duplicates)
        seen = set()
        result = []
        for i in indices:
            if i not in seen:
                seen.add(i)
                result.append(options[i])
        
        return result
    
    except ValueError as e:
        if "invalid literal" in str(e):
            raise ValueError(f"Invalid input format. Expected space or comma-separated numbers (e.g., 1 3 5)")
        raise
