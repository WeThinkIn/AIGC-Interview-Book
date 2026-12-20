# 1977. 划分数字的方案数

[力扣中国站原题](https://leetcode.cn/problems/number-of-ways-to-separate-numbers/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1901-2000.md)

将数字串切分成无前导零的正整数，要求数列非递减，求合法切分数。

## 按末段长度递推，用单调指针比较等长相邻数字

外层依次允许末段长度达到 w。固定起点 i，新段前面以更短数字结尾的所有方案无条件可接，前一段等长时要比较两段数字。用相隔 w 的两个位置找第一处不同，随着 i 增加只向右移动。

## 为什么成立

更短的无前导零正数必然更小。若前面相邻的等长数字不大于当前数，就能使用本轮已算出的前缀方案数，否则只用上一轮结果。两种情况恰好覆盖全部可接方案。比较指针每轮总共只移动线性次。

## Python 3 实现

```python
class Solution:
    def numberOfCombinations(self, num):
        if num[0] == "0":
            return 0
        mod = 1000000007
        n = len(num)
        prev = [1] + [0] * n
        for width in range(1, n + 1):
            cur = prev.copy()
            diff = 0
            for i in range(n - width + 1):
                if num[i] == "0":
                    continue
                count = prev[i]
                if i >= width:
                    start = i - width
                    if diff < start:
                        diff = start
                    while diff < i and num[diff] == num[diff + width]:
                        diff += 1
                    if diff >= i or num[diff] < num[diff + width]:
                        count = cur[i]
                val = cur[i + width] + count
                cur[i + width] = val - mod if val >= mod else val
            prev = cur
        return prev[n]
```

时间为 O(n²)，辅助空间为 O(n)。

## 边界与验证

起点为零的段不能作为正数。空前缀有一种接法，整串以零开头则没有合法切分。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

字符串 · 动态规划 · 前缀和

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
