# 1491. 去掉最低工资和最高工资后的工资平均值

[力扣中国站原题](https://leetcode.cn/problems/average-salary-excluding-the-minimum-and-maximum-salary/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1401-1500.md)

去除一份最高工资和一份最低工资后，计算剩余工资的平均数。

## 从总和中扣除两个极值

分别统计总和、最大值和最小值，扣除两项再除以人数减二。

## 为什么成立

全部工资之和减去被排除两人的工资，正好是剩余各人的总和。人数也相应减少二。

## Python 3 实现

```python
class Solution:
    def average(self, salary):
        return (sum(salary) - min(salary) - max(salary)) / (len(salary) - 2)
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

至少三个人，分母始终为正。使用浮点除法保留小数。

本地通过 2 组公开输入和 82 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
