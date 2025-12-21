"""
LangSmith Utility Scripts

Command-line tools for interacting with LangSmith monitoring and analytics.
"""

import sys
from langsmith_integration import get_monitor


def show_project_stats():
    """Display statistics for the current LangSmith project."""
    monitor = get_monitor()
    
    if not monitor.enabled:
        print("❌ LangSmith monitoring is not enabled.")
        print("   Set LANGSMITH_TRACING_V2=true in your .env file to enable.")
        return
    
    print(f"\n{'='*60}")
    print(f"LangSmith Project Statistics")
    print(f"{'='*60}\n")
    
    stats = monitor.get_project_stats()
    
    if stats:
        print(f"Project Name:  {stats.get('project_name')}")
        print(f"Total Runs:    {stats.get('total_runs')}")
        if stats.get('last_run'):
            print(f"Last Run:      {stats.get('last_run')}")
        print(f"\n✓ View detailed traces at: https://smith.langchain.com/")
        print(f"  Project URL: https://smith.langchain.com/o/YOUR_ORG/projects/p/{monitor.project_name}")
    else:
        print("❌ Could not retrieve project statistics.")
        print("   Check your LANGSMITH_API_KEY and internet connection.")
    
    print()


def enable_tracing():
    """Enable LangSmith tracing."""
    from langsmith_integration import enable_langsmith_tracing
    enable_langsmith_tracing()


def disable_tracing():
    """Disable LangSmith tracing."""
    from langsmith_integration import disable_langsmith_tracing
    disable_langsmith_tracing()


def test_connection():
    """Test connection to LangSmith API."""
    monitor = get_monitor()
    
    print(f"\n{'='*60}")
    print(f"LangSmith Connection Test")
    print(f"{'='*60}\n")
    
    print(f"Tracing Enabled: {monitor.enabled}")
    print(f"Project Name:    {monitor.project_name}")
    
    if monitor.enabled and monitor.client:
        try:
            # Try to get project info
            stats = monitor.get_project_stats()
            if stats:
                print(f"\n✓ Successfully connected to LangSmith!")
                print(f"  Found {stats.get('total_runs', 0)} runs in project '{monitor.project_name}'")
            else:
                print(f"\n⚠ Connected but could not retrieve project stats.")
        except Exception as e:
            print(f"\n❌ Connection failed: {e}")
    else:
        print(f"\n❌ LangSmith is not enabled or not configured.")
        print(f"   Check your .env file for:")
        print(f"   - LANGSMITH_API_KEY")
        print(f"   - LANGSMITH_TRACING_V2=true")
        print(f"   - LANGSMITH_PROJECT (optional)")
    
    print()


def main():
    """Main CLI entry point."""
    if len(sys.argv) < 2:
        print("Usage: python langsmith_utils.py [command]")
        print("\nCommands:")
        print("  stats      - Show project statistics")
        print("  enable     - Enable LangSmith tracing")
        print("  disable    - Disable LangSmith tracing")
        print("  test       - Test connection to LangSmith API")
        return
    
    command = sys.argv[1].lower()
    
    if command == "stats":
        show_project_stats()
    elif command == "enable":
        enable_tracing()
    elif command == "disable":
        disable_tracing()
    elif command == "test":
        test_connection()
    else:
        print(f"❌ Unknown command: {command}")
        print("   Use: stats, enable, disable, or test")


if __name__ == "__main__":
    main()
