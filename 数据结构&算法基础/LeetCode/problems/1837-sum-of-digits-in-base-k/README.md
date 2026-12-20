# 1837. K 进制表示下的各位数字总和

[力扣中国站原题](https://leetcode.cn/problems/sum-of-digits-in-base-k/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1801-1900.md)

求正整数 n 在 k 进制下的数位和。

## 反复取余累加各位数字

不断对 k 做带余除法，把余数累加，并用商继续处理高位。

## 为什么成立

每一步余数就是当前最低位，商正好去掉这一位。商变为零时所有位都被取出一次。

## Python 3 实现

```python
class Solution:
    def sumBase(self, n, k):
        ans = 0
        while n:
            n, d = divmod(n, k)
            ans += d
        return ans
```

时间为 O(logₖ n)，辅助空间为 O(1)。

## 边界与验证

n 小于 k 时只有一位，答案为 n。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
