# 647. 回文子串

[力扣中国站原题](https://leetcode.cn/problems/palindromic-substrings/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0601-0700.md)

[本题判题记录](https://leetcode.cn/problems/palindromic-substrings/submissions/764150917/)已核对 132/132 个用例。运行时间 5 ms，击败 **98.35%**，内存 19.2 MB，击败 56.37%。 [查看同语言对比](../../官方判题.md)

统计回文子串的出现次数，位置不同就分别计数。

## 用 Manacher 半径统计所有回文中心

在相邻字符间插入分隔符，使奇偶长度的中心统一。利用当前最右回文区间内的对称位置初始化半径，再向外延伸。

## 为什么成立

镜像半径与右边界距离的较小值一定有效。对每个中心，半径每增加两步就多出一个原串回文，故贡献为半径加一后整除二。

## Python 3 实现

```python
class Solution:
    def countSubstrings(self, s):
        text = "|" + "|".join(s) + "|"
        radius = [0] * len(text)
        center = right = answer = 0
        for i in range(len(text)):
            r = min(right - i, radius[2 * center - i]) if i < right else 0
            while (
                i > r and i + r + 1 < len(text) and text[i - r - 1] == text[i + r + 1]
            ):
                r += 1
            radius[i] = r
            if i + r > right:
                center, right = i, i + r
            answer += (r + 1) // 2
        return answer
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

分隔符不能出现在原串中。每轮至多一次失败比较，成功扩展超过已有边界时会推进最右位置。

本地通过 2 组公开输入和 1022 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

双指针 · 字符串 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
