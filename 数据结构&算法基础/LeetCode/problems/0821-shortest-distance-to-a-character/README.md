# 821. 字符的最短距离

[力扣中国站原题](https://leetcode.cn/problems/shortest-distance-to-a-character/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0801-0900.md)

求每个位置到最近指定字符的距离。

## 左右各扫描一次保留最近位置

正向扫描时记录上一次出现的目标字符位置，先写入到左侧的距离。反向再用最近右侧位置的距离更新。

## 为什么成立

最近的目标一定是当前位置左侧最后一次出现或右侧第一次出现，两个方向扫描正好各得到一个候选。

## Python 3 实现

```python
class Solution:
    def shortestToChar(self, s, c):
        n = len(s)
        pos = -n
        ans = []
        for i, x in enumerate(s):
            if x == c:
                pos = i
            ans.append(i - pos)
        pos = 2 * n
        for i in range(n - 1, -1, -1):
            if s[i] == c:
                pos = i
            if pos - i < ans[i]:
                ans[i] = pos - i
        return ans
```

时间为 O(n)，辅助空间为 O(1)，不计输出。

## 边界与验证

哨兵设置在字符串两端足够远的位置，不存在的方向不会覆盖真实距离。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 双指针 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
