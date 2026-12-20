# 1603. 设计停车系统

[力扣中国站原题](https://leetcode.cn/problems/design-parking-system/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1601-1700.md)

停车场有三种固定类型车位，判断每辆到达的汽车能否停进对应类型。

## 按车辆类型直接维护余量

将车位余量放入与车型编号对应的数组位置。到达时先检查余额，有空位才扣减。

## 为什么成立

每次成功只会占用一个对应车位，失败不改变余量，因此数组始终准确反映各类型剩余容量。

## Python 3 实现

```python
class ParkingSystem:
    def __init__(self, big, medium, small):
        self.available = [0, big, medium, small]

    def addCar(self, carType):
        if not self.available[carType]:
            return False
        self.available[carType] -= 1
        return True
```

时间为 O(1)，辅助空间为 O(1)。

## 边界与验证

车位不能跨类型借用。初始余量可以为零。

本地通过 1 组公开输入和 66 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

设计 · 计数 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
