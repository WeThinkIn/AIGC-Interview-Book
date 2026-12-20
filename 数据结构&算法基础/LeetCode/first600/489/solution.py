class Solution:
    def cleanRoom(self, robot):
        directions = ((-1, 0), (0, 1), (1, 0), (0, -1))
        visited = {(0, 0)}
        stack = [[0, 0, 0, 0]]
        robot.clean()
        while stack:
            r, c, entry, done = stack[-1]
            if done == 4:
                stack.pop()
                if stack:
                    robot.turnRight()
                    robot.turnRight()
                    robot.move()
                    robot.turnRight()
                    robot.turnRight()
                    robot.turnRight()
                continue
            heading = (entry + done) % 4
            dr, dc = directions[heading]
            p = (r + dr, c + dc)
            stack[-1][3] += 1
            if p not in visited and robot.move():
                visited.add(p)
                robot.clean()
                stack.append([*p, heading, 0])
            else:
                robot.turnRight()
