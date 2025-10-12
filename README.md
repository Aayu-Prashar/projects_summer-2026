# my-projects
A collection of my undergrad coding projects—classwork and passion builds alike. From data structures to algorithmic puzzles in Python and C++, each reflects my growth. I’ve shared not just the code, but my problem-solving journey, lessons learned, and evolving mindset.

project 1 is stone paper scissors game 
import random

user_wins = 0
computer_wins = 0

for i in range(3):
    user = input("Choose stone, paper or scissors: ")
    computer = random.choice(["stone", "paper", "scissors"])
    print("Computer chose:", computer)

    if user == computer:
        print("Draw")
    elif (user == "stone" and computer == "scissors") or \
         (user == "paper" and computer == "stone") or \
         (user == "scissors" and computer == "paper"):
        print("You win this round")
        user_wins += 1
    else:
        print("Computer wins this round")
        computer_wins += 1

if user_wins > computer_wins:
    print("You win!")
else:
    print("Computer wins!")


