import pandas as pd
import matplotlib.pyplot as plt
ipl_data = {
    "Team": ["Falcons", "Strikers", "Thunder", "Warriors", "Titans", "Blazers"],
    "Matches": [14, 14, 14, 14, 14, 14],
    "Wins": [11, 9, 8, 7, 5, 4],
    "Losses": [3, 5, 6, 7, 9, 10],
    "Net_Run_Rate": [1.45, 1.01, 0.82, 0.15, -0.42, -1.10]
}
df = pd.DataFrame(ipl_data)
print("\n IPL DATA ANALYSIS \n")
print(df)
print("\nTeam with Highest Wins:")
print(df.loc[df["Wins"].idxmax(), "Team"])

print("\nAverage Wins:")
print(df["Wins"].mean())

print("\nTeams Sorted by Wins:\n")
print(df.sort_values(by="Wins", ascending=False))

plt.bar(df["Team"], df["Wins"])
plt.xlabel("Teams")
plt.ylabel("Wins")
plt.title("IPL Team Performance")
plt.show()