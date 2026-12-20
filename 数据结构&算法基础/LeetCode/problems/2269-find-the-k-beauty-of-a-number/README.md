# 2269. 找到一个数字的 K 美丽值

[力扣中国站原题](https://leetcode.cn/problems/find-the-k-beauty-of-a-number/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2201-2300.md)

给定一个整数，求它的所有定长十进制子串中有多少个表示原数的非零因数。

## 逐个检查定长十进制窗口

把原数转成字符串，枚举长度为 k 的各个窗口，解析成整数并用取余判断整除。

## 为什么成立

窗口起点从零到 d−k，覆盖全部可能的连续 k 位且各取一次。非零窗口使原数取余为零正是因数的定义。

## Python 3 实现

```python
class Solution:
    def divisorSubstrings(self, num, k):
        s = str(num)
        count = 0
        for i in range(len(s) - k + 1):
            x = int(s[i : i + k])
            if x and num % x == 0:
                count += 1
        return count
```

时间为 O(dk)，d 为数位数，辅助空间为 O(k) 临时切片，另需 O(d) 存放数字串。

## 边界与验证

允许前导零，整个窗口都是零则跳过。相同字符串出现在不同位置时要分别统计。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数学 · 字符串 · 滑动窗口

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
