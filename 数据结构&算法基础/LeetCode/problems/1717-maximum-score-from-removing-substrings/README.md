# 1717. 删除子字符串的最大得分

[力扣中国站原题](https://leetcode.cn/problems/maximum-score-from-removing-substrings/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1701-1800.md)

反复删除相邻的 ab 或 ba 获得不同分数，求最大累计收益。

## 优先消去高分方向再结算反向配对

选高分的字符顺序为优先方向。逐段扫描只含 a 和 b 的连续片段，遇到能与此前剩余首字符组成高分对的字母就立刻结算。段末按剩余两类的较小数量结算低分对。

## 为什么成立

片段里每次都消耗一个 a 和一个 b，因此能删除的总对数最多是两者数量的较小者。优先方向的贪心使这类配对尽量多，剩下字符只会按反向排列，仍能凑满总对数。

## Python 3 实现

```python
class Solution:
    def maximumGain(self, s, x, y):
        if x < y:
            x, y = y, x
            first, second = "b", "a"
        else:
            first, second = "a", "b"
        left = right = ans = 0
        for c in s:
            if c == first:
                left += 1
            elif c == second:
                if left:
                    left -= 1
                    ans += x
                else:
                    right += 1
            else:
                ans += min(left, right) * y
                left = right = 0
        return ans + min(left, right) * y
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

其他字母不可删除，会永久分隔两段。应在换段和整串结束时都结算剩余收益。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

栈 · 贪心 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
