# 2469. 温度转换

[力扣中国站原题](https://leetcode.cn/problems/convert-the-temperature/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2401-2500.md)

将给定摄氏温度依次换算成开尔文和华氏温度。

## 按温标换算公式直接计算

摄氏度加 273.15 得到开尔文，摄氏度乘 1.8 再加 32 得到华氏度，按规定顺序放入结果数组。

## 为什么成立

两种温标和摄氏温标之间都为一次函数。开尔文与摄氏度的每度间距相同，华氏度每摄氏度变化 1.8 度，零点偏移分别是上述常数。

## Python 3 实现

```python
class Solution:
    def convertTemperature(self, celsius):
        return [celsius + 273.15, celsius * 1.8 + 32]
```

时间为 O(1)，辅助空间为 O(1)。

## 边界与验证

允许浮点误差，直接返回计算值，避免提前截断小数。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
