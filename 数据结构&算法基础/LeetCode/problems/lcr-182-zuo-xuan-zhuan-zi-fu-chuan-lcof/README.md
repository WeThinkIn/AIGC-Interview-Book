# LCR 182. 动态口令

[力扣中国站原题](https://leetcode.cn/problems/zuo-xuan-zhuan-zi-fu-chuan-lcof/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

把指定长度的字符串前缀整体移动到末尾，保持两部分内部顺序。

## 把前缀与后缀交换位置

在 target 对应的边界切成两段，先输出后缀，再接上原来的前缀。

## 为什么成立

原位置不小于 target 的字符向左移 target 位，其余字符移动到新串末尾。两个切片互不交叠且覆盖全部字符。

## Python 3 实现

```python
class Solution:
    def dynamicPassword(self, password, target):
        return password[target:] + password[:target]
```

时间为 O(n)，辅助空间为 O(n) 含切片。

## 边界与验证

切割点属于后缀。前缀的最后一个字符位于 target−1，不能重复加入边界字符。

本地通过 2 组公开输入和 70 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数学 · 双指针 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
