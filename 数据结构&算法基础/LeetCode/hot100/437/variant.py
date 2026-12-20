class Solution:
    def pathSum(self, root, targetSum):
        counts = {0: 1}
        get = counts.get

        def remove(value):
            if counts[value] == 1:
                del counts[value]
            else:
                counts[value] -= 1

        def rest(p, total):
            tasks = [(p, total)]
            answer = 0
            while tasks:
                node, v = tasks.pop()
                if node is None:
                    remove(v)
                    continue
                v += node.val
                answer += get(v - targetSum, 0)
                counts[v] = get(v, 0) + 1
                tasks.append((None, v))
                if node.right:
                    tasks.append((node.right, v))
                if node.left:
                    tasks.append((node.left, v))
            return answer

        def visit(p, prev, depth):
            if not p:
                return 0
            if depth == 256:
                return rest(p, prev)
            current = prev + p.val
            found = get(current - targetSum, 0)
            counts[current] = get(current, 0) + 1
            if p.left:
                found += visit(p.left, current, depth + 1)
            if p.right:
                found += visit(p.right, current, depth + 1)
            remove(current)
            return found

        return visit(root, 0, 0)
