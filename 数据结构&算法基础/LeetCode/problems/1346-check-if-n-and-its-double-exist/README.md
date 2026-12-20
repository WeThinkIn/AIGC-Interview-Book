# 1346. 检查整数及其两倍数是否存在

[力扣中国站原题](https://leetcode.cn/problems/check-if-n-and-its-double-exist/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1301-1400.md)

判断是否存在两个不同下标，其中一个数为另一个数的两倍。

## 单遍检查倍数和整数一半

对当前值既查二倍值，也在它是偶数时查一半。完成查询后才把当前值加入集合。

## 为什么成立

任意一对满足条件的下标都会在较晚的下标被扫描时以其中一种方向命中。先查后加排除了同一元素与自身匹配。

## Python 3 实现

```python
class Solution:
    def checkIfExist(self, arr):
        seen = set()
        for x in arr:
            if x * 2 in seen or (x % 2 == 0 and x // 2 in seen):
                return True
            seen.add(x)
        return False
```

时间为 O(n) 期望，辅助空间为 O(n)。

## 边界与验证

零必须出现至少两次才可以组成一对。负偶数同样可以做整除。

本地通过 2 组公开输入和 84 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 双指针 · 二分查找

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
