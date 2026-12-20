class Solution:
    def canVisitAllRooms(self, rooms):
        seen = {0}
        todo = [0]
        while todo:
            for x in rooms[todo.pop()]:
                if x not in seen:
                    seen.add(x)
                    todo.append(x)
        return len(seen) == len(rooms)
