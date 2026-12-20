# 9. 回文数

[返回保留目录](../README.md) · [原有版本与官网成绩](../../first600/9/README.md) · [源码](variant.py) · [本地记录](verification.json)

## 逐对比较最高位与最低位

先找到最高十进制位的权重，再比较首尾两位并同时去掉它们。权重每次除以 100，因此中间的零不会被跳过。负数直接排除，数字 0 可直接通过。时间 O(log(x+1))，辅助空间 O(1)。

该 Python 3 版本已通过 3 组公开样例和 100 组补充测试。它在本次题单缩小前完成，未提交官网，不参与官网成绩排序。

```python
class Solution:
    def isPalindrome(self, x: int) -> bool:
        if x < 0:
            return False
        place = 1
        while place * 10 <= x:
            place *= 10
        while place >= 10:
            if x // place != x % 10:
                return False
            x = x % place // 10
            place //= 100
        return True
```
