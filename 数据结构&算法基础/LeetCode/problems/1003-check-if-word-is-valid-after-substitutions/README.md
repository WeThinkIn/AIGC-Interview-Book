# 1003. 检查替换后的词是否有效

[力扣中国站原题](https://leetcode.cn/problems/check-if-word-is-valid-after-substitutions/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1001-1100.md)

判断能否从空串出发，每次在任意位置插入 abc，最终得到目标字符串。

## 遇到 c 就消除最近的 ab

逆向考虑删除连续的 abc。扫描中只暂存 a 和 b，每次遇到 c 时检查栈顶两项是否刚好是 a、b 并删除。

## 为什么成立

合法串至少存在一种反向删除顺序。两个 abc 不会部分重叠，删除任意一个现成的 abc 都不妨碍其余删除。最早尚未处理的 c 也无法与后续字符组成 abc。

## Python 3 实现

```python
class Solution:
    def isValid(self, s):
        stack = []
        for c in s:
            if c == "c":
                if len(stack) < 2 or stack[-2] != "a" or stack[-1] != "b":
                    return False
                stack.pop()
                stack.pop()
            else:
                stack.append(c)
        return not stack
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

若栈顶不匹配就立刻失败。遍历结束仍有残留字符也无法从空串得到。

本地通过 3 组公开输入和 72 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

栈 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
