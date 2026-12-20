# 1556. 千位分隔数

[力扣中国站原题](https://leetcode.cn/problems/thousand-separator/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1501-1600.md)

在非负整数的十进制表示中从右到左每三位添加一个点号。

## 使用十进制分组格式替换分隔符

利用标准格式化按三位分组，再把生成的逗号统一替换成题目的点号。

## 为什么成立

标准十进制分组在最低位一侧每满三位设置分隔符。替换仅改变分隔符本身，数字顺序与分组位置均保持不变。

## Python 3 实现

```python
class Solution:
    def thousandSeparator(self, n):
        return format(n, ",").replace(",", ".")
```

时间为 O(L)，L 为十进制位数，辅助空间为 O(L)。

## 边界与验证

不足四位时不会插入任何分隔符，零单独输出为零。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
