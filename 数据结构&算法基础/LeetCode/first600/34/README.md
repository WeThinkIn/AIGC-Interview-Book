# 34. 在排序数组中查找元素的第一个和最后一个位置

中等 · 算法 · [原题](https://leetcode.cn/problems/find-first-and-last-position-of-element-in-sorted-array/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../33/README.md) · [下一题](../35/README.md)

找出升序数组中目标值第一次和最后一次出现的位置，缺失时两项都返回 −1。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/find-first-and-last-position-of-element-in-sorted-array/submissions/764029686/) | 88/88 | 0 ms | 100.00% | 20.4 MB | 38.90% |
| [C++](solution.cpp) | [官网通过](https://leetcode.cn/problems/find-first-and-last-position-of-element-in-sorted-array/submissions/764168462/) | 88/88 | 0 ms | 100.00% | 17.1 MB | 87.01% |
| [Java](Solution.java) | [官网通过](https://leetcode.cn/problems/find-first-and-last-position-of-element-in-sorted-array/submissions/764168519/) | 88/88 | 0 ms | 100.00% | 47.5 MB | 30.18% |

</div>

## 分别寻找等值段的左边界和右开边界

先用 bisect_left 定位第一个不小于目标的位置，确认命中后，从这里继续找第一个严格大于目标的位置，将其减一得到最右下标。

### 为什么成立

有序性保证所有等值项连续。下界之前全小于目标，上界之后全大于目标，两条边界中间只能是目标值。

时间复杂度为 `O(log n)`，辅助空间为 `O(1)`。

### 边界条件

先二分命中一点再向两边线性扩展，在全相等输入上会退化成线性查找。空数组需先判下界是否越界。

### Python 3

```python
from bisect import bisect_left, bisect_right


class Solution:
    def searchRange(self, nums, target):
        lo = bisect_left(nums, target)
        if lo == len(nums) or nums[lo] != target:
            return [-1, -1]
        return [lo, bisect_right(nums, target, lo) - 1]
```

## C++ 与 Java 的实现细节

分别找第一处大于等于目标和第一处严格大于目标的位置，后者减一得到右端点。无需对目标值加一，可处理最大整数。时间 O(log n)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    vector<int> searchRange(vector<int>& nums, int target) {
        auto p = lower_bound(nums.begin(), nums.end(), target);
        if (p == nums.end() || *p != target) return {-1, -1};
        auto q = upper_bound(p, nums.end(), target);
        return {int(p - nums.begin()), int(q - nums.begin() - 1)};
    }
};
```

### Java

```java
class Solution {
    private int first(int[] nums, int target, boolean strict) {
        int l = 0, r = nums.length;
        while (l < r) {
            int m = (l + r) >>> 1;
            if (nums[m] < target || (strict && nums[m] == target))
                l = m + 1;
            else
                r = m;
        }
        return l;
    }
    public int[] searchRange(int[] nums, int target) {
        int left = first(nums, target, false);
        if (left == nums.length || nums[left] != target)
            return new int[] {-1, -1};
        return new int[] {left, first(nums, target, true) - 1};
    }
}
```

## 本地复核

Python 3 通过 3 + 45 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
