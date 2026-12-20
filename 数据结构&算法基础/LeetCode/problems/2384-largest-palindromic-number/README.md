# 2384. 最大回文数字

[力扣中国站原题](https://leetcode.cn/problems/largest-palindromic-number/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2301-2400.md)

可重排和舍弃部分数位，构造尽可能大的无前导零回文整数。

## 优先放入较大的数字对，再选最大中心位

从九到零统计每个数字可以组成的对数，依次放到左半段。出现奇数次的最大数字留给中心，最后镜像左半段。若没有非零数字对，就跳过所有零对。

## 为什么成立

正整数优先比较位数，使用所有合法数对能得到最长回文。位数相同则从高位比较，左半段降序和最大的可用中心分别达到最优。唯一例外是零不能作为多位数的首位。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def largestPalindromic(self, num):
        count = Counter(num)
        half = ""
        mid = ""
        for c in "9876543210":
            pairs, odd = divmod(count[c], 2)
            if c != "0" or half:
                half += c * pairs
            if odd and not mid:
                mid = c
        return half + mid + half[::-1] or "0"
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

全是零时返回单个零。只有一个非零数字且其余全为零时不能用零包围它。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 哈希表 · 字符串 · 计数

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
