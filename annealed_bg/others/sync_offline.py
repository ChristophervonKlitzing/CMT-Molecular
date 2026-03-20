import glob
import os
import subprocess
import sys

##### Helper script to sync offline wandb runs #####

args = sys.argv
if len(args) > 1:
    all_files = args[1:]
else:
    to_be_synced_dir = "./to_be_synced/"
    running_files = glob.glob(os.path.join(to_be_synced_dir, "*.running"))
    finished_files = glob.glob(os.path.join(to_be_synced_dir, "*.finished"))
    all_files = running_files + finished_files

print("Found", len(all_files), "files to sync...")

for file in all_files:
    filename = os.path.basename(file)
    wandb_id = filename.split(".")[0]

    print("Syncing", wandb_id, "...")

    try:
        # Path to the wandb dir can be read from the first line of `file`:
        with open(file, "r") as f:
            wandb_dir = f.readline().strip()
            wandb_dir = os.path.dirname(wandb_dir)  # remove the last part of the path

            # Temporarilly move the checkpoints, such that they are not synced:
            checkpoints_dir_path = os.path.join(wandb_dir, "files", "checkpoints")
            moved_checkpoints = False
            if os.path.exists(checkpoints_dir_path):
                checkpoints_temp_path = "./temp_ckp_" + wandb_id
                os.makedirs(checkpoints_temp_path, exist_ok=True)
                subprocess.run(
                    f"mv {checkpoints_dir_path}/* {checkpoints_temp_path}/",
                    shell=True,
                    check=True,
                )
                print("Moved checkpoints to temp folder.")
                moved_checkpoints = True

            # The same for figures_pickled:
            figures_pickled_dir_path = os.path.join(
                wandb_dir, "files", "figures_pickled"
            )
            moved_figures_pickled = False
            if (
                os.path.exists(figures_pickled_dir_path)
                and len(glob.glob(figures_pickled_dir_path + "/*")) > 0
            ):
                figures_pickled_temp_path = "./temp_figures_pickled_" + wandb_id
                os.makedirs(figures_pickled_temp_path, exist_ok=True)
                subprocess.run(
                    f"mv {figures_pickled_dir_path}/* {figures_pickled_temp_path}/",
                    shell=True,
                    check=True,
                )
                print("Moved figures_pickled to temp folder.")
                moved_figures_pickled = True

            # command = f"wandb sync --include-offline ./offline-*{wandb_id}"
            command = f"wandb sync --include-offline {wandb_dir}"

            result = subprocess.run(command, shell=True, capture_output=True, text=True)

            # Check if sync was successful
            if "... done." in result.stdout:
                print("Done.")

                if filename.split(".")[1] == "finished":
                    os.rename(file, file.replace("finished", "finished_synced"))

            else:
                print("Error syncing:", "\n", result.stdout, "\n", result.stderr)

    except Exception as e:
        print("Error syncing wandb_id:", wandb_id)
        print(e)

    # Move the checkpoints back:
    if moved_checkpoints:
        subprocess.run(
            f"mv {checkpoints_temp_path}/* {checkpoints_dir_path}/",
            shell=True,
            check=True,
        )
        os.rmdir(checkpoints_temp_path)
        print("Moved checkpoints back.")

    # Move the figures_pickled back:
    if moved_figures_pickled:
        subprocess.run(
            f"mv {figures_pickled_temp_path}/* {figures_pickled_dir_path}/",
            shell=True,
            check=True,
        )
        os.rmdir(figures_pickled_temp_path)
        print("Moved figures_pickled back.")
