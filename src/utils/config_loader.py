# import yaml

# def load_config(path):
#     with open(path, "r") as f:
#         return yaml.safe_load(f)
import os
import yaml


def get_project_root():
    """
    Returns the absolute path to the project root directory.
    """
    return os.path.abspath(
        os.path.join(os.path.dirname(__file__), "../../")
    )


def load_config(relative_path: str):
    """
    Load YAML config file using path relative to project root.

    Example:
        load_config("config/model_config.yaml")
    """
    project_root = get_project_root()
    full_path = os.path.join(project_root, relative_path)

    if not os.path.exists(full_path):
        raise FileNotFoundError(
            f"Config file not found at: {full_path}"
        )
    print("Loading config from:", full_path)


    with open(full_path, "r") as f:
        return yaml.safe_load(f)
