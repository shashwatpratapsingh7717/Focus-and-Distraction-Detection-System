import csv
import time
import matplotlib.pyplot as plt

log_file = "focus_logs.csv"

def load_logs():
    distracted_times = []
    with open(log_file, "r") as f:
        reader = csv.reader(f)
        next(reader)  # skip header
        for row in reader:
            if row[1] == "DISTRACTED":
                distracted_times.append(row[0])
    return distracted_times


def show_summary(start_time):
    end_time = time.time()
    session_duration = end_time - start_time  # seconds

    distracted_events = load_logs()
    distraction_count = len(distracted_events)

    # Estimate distraction time = count * 2 sec
    distracted_time = distraction_count * 2
    focused_time = session_duration - distracted_time

    if session_duration > 0:
        focus_percent = (focused_time / session_duration) * 100
    else:
        focus_percent = 0

    print("\n========== SESSION SUMMARY ==========\n")
    print(f"Total Session Time     : {session_duration:.2f} sec")
    print(f"Focused Time           : {focused_time:.2f} sec")
    print(f"Distracted Time        : {distracted_time:.2f} sec")
    print(f"Total Distractions     : {distraction_count}")
    print(f"Focus Percentage       : {focus_percent:.2f}%")
    print("\n=====================================\n")

    # --- Graph ---
    labels = ['Focused', 'Distracted']
    values = [focused_time, distracted_time]

    plt.bar(labels, values)
    plt.title("Focus vs Distraction Time")
    plt.xlabel("Category")
    plt.ylabel("Time (seconds)")
    plt.show()


# Example usage:
# Start the timer when focus system starts
start_time = time.time()

print("Run your focus detection program...")
input("Press Enter after your session ends to show summary → ")

show_summary(start_time)
