"""
report.py

Console and Markdown reporting helpers for scripts and examples (no dependencies).

Functions
---------
printStage      : print a stage banner
tableToMarkdown : render a table (e.g. a prettytable.PrettyTable) as a GitHub-flavored Markdown table
"""


def printStage(name, width=100):
    """Print a stage banner: the name between two rules of the given width."""
    print(f"\n{'=' * width}\n{name}\n{'=' * width}")


def tableToMarkdown(table):
    """
    Render a table as a GitHub-flavored Markdown table

    Parameters
    ----------
    table : prettytable.PrettyTable or any object with field_names and rows
        Table to render (cells are converted with str)

    Returns
    -------
    markdown : str
    """
    lines = ["| " + " | ".join(table.field_names) + " |", "|" + "---|" * len(table.field_names)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in table.rows]
    return "\n".join(lines)
