# 1405. 最长快乐字符串

[力扣中国站原题](https://leetcode.cn/problems/longest-happy-string/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1401-1500.md)

用给定数量上限的三种字母构造最长字符串，任一字母不能连续出现三次。

## 优先消耗剩余最多且不会三连的字符

每轮将三个剩余计数降序排列。若最多的字符会造成三连，临时选第二多的字符打断连续段。

## 为什么成立

设最多的字符有 M 个，其他字符共 R 个。其他字符只能切出 R+1 个空隙，最多容纳 2(R+1) 个该字符。若 M 过多，算法每放两个就插入一个其他字符，达到上界。若起初可放完，优先消耗最多者能维持各字符不超过其余字符可提供的空位，遇到两连时用次多者恢复间隔。

## Python 3 实现

```python
class Solution:
    def longestDiverseString(self, a, b, c):
        items = [[a, "a"], [b, "b"], [c, "c"]]
        out = []
        while True:
            items.sort(reverse=True)
            j = int(len(out) >= 2 and out[-1] == out[-2] == items[0][1])
            if items[j][0] == 0:
                break
            items[j][0] -= 1
            out.append(items[j][1])
        return "".join(out)
```

时间为 O(a+b+c)，辅助空间为 O(1) 计数，另需 O(a+b+c) 构造结果。

## 边界与验证

允许并列的最长解。只剩一种字母且末尾已经连用两次时应停止。

本地通过 2 组公开输入和 82 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 字符串 · 堆（优先队列）

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
