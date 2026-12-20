# 2578. 最小和分割

[力扣中国站原题](https://leetcode.cn/problems/split-with-minimum-sum/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2501-2600.md)

重新分配一个整数的所有数位，组成两个数，使两数之和最小。

## 按位权从大到小交替分配数字

将数字从小到大排列，交替放到两个数中，再把这两个十进制数相加。

## 为什么成立

两数的长度差若超过一，可将较长数的最高位移到较短数前面而不增大总和。长度均衡后，把较小数字放在较高位才能使各位加权和最小。

## Python 3 实现

```python
class Solution:
    def splitNum(self, num):
        s = "".join(sorted(str(num)))
        return int(s[::2]) + int(s[1::2])
```

时间为 O(d log d)，d 为位数，辅助空间为 O(d)。

## 边界与验证

允许前导零。位数为奇数时其中一个数多一位。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数学 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
