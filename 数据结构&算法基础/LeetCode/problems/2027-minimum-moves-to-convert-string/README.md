# 2027. 转换字符串的最少操作次数

[力扣中国站原题](https://leetcode.cn/problems/minimum-moves-to-convert-string/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2001-2100.md)

每次可选连续三个字符全部变为 O，求消去全部 X 的最少操作数。

## 每次从最左未覆盖的 X 尽量往右覆盖

从左向右寻找仍为 X 的最早位置。找到就计入一次操作并跳过三个位置，其他位置直接略过。

## 为什么成立

最左的未处理 X 必须被某次操作覆盖。覆盖它的长度三窗口最多可以延伸到其后两格，尽量右移不会损害已处理前缀，因此这种选择始终可行且最省。

## Python 3 实现

```python
class Solution:
    def minimumMoves(self, s):
        ans = i = 0
        while i < len(s):
            if s[i] == "X":
                ans += 1
                i += 3
            else:
                i += 1
        return ans
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

末尾不足三格时实际窗口可向左贴齐串尾，仍只需一次。题目保证长度至少为三。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
