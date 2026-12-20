# 2375. 根据模式串构造最小数字

[力扣中国站原题](https://leetcode.cn/problems/construct-smallest-number-from-di-string/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2301-2400.md)

用一至九中不重复的数字，按升降模式构造字典序最小的数字串。

## 按下降段反转连续的最小可用数字

按一到模式长度加一的顺序入栈，每遇到上升要求或到达结尾，就把积累的连续数字倒序输出。

## 为什么成立

若当前位置开始有 t 个连续下降要求，首位后必须留下 t 个更小的可用数。选剩余数字里第 t+1 小的作为首位已经最小，后面 t 个只能按降序使用更小的数。下一段的数字全部更大，自动满足段间上升。

## Python 3 实现

```python
class Solution:
    def smallestNumber(self, pattern):
        out = []
        stack = []
        for i in range(len(pattern) + 1):
            stack.append(str(i + 1))
            if i == len(pattern) or pattern[i] == "I":
                out.extend(reversed(stack))
                stack.clear()
        return "".join(out)
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

结尾下降段也必须清空栈。相邻多个上升要求会形成连续的单数字段。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

栈 · 贪心 · 字符串 · 回溯

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
