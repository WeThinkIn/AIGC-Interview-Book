# 34. 在排序数组中查找元素的第一个和最后一个位置

Hot 100 · 第 65 题 · 二分查找

中等 · 算法 · [原题](https://leetcode.cn/problems/find-first-and-last-position-of-element-in-sorted-array/) · [Hot 100 目录](../README.md) · [验证记录](verification.json) · [上一题](../74/README.md) · [下一题](../33/README.md)

在有序数组中，找出目标值第一次和最后一次出现的下标。

**数据范围与要求**　数组按非递减顺序排列，可以为空，最多 100,000 项。元素和目标的绝对值不超过 10⁹。须在 O(log n) 时间内找到两个边界，缺失时返回 [−1,−1]。

Python 3 本次推荐[对照解](variant.py)。时间击败率并列最高，按内存击败率选出。

C++ 本次推荐[对照解](alternative.cpp)。时间击败率并列最高，按内存击败率选出。

Java 本次推荐[对照解](Alternative.java)。时间击败率并列最高，按内存击败率选出。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3 · 基础解](main.py) | [官网通过](https://leetcode.cn/problems/find-first-and-last-position-of-element-in-sorted-array/submissions/764029686/) | 88/88 | 0 ms | 100.00% | 20.4 MB | 38.90% |
| [Python 3 · 对照解](variant.py) | [官网通过](https://leetcode.cn/problems/find-first-and-last-position-of-element-in-sorted-array/submissions/764230900/) | 88/88 | 0 ms | 100.00% | 20.2 MB | 68.51% |
| [C++ · 基础解](solution.cpp) | [官网通过](https://leetcode.cn/problems/find-first-and-last-position-of-element-in-sorted-array/submissions/764168462/) | 88/88 | 0 ms | 100.00% | 17.1 MB | 87.01% |
| [C++ · 对照解](alternative.cpp) | [官网通过](https://leetcode.cn/problems/find-first-and-last-position-of-element-in-sorted-array/submissions/764230985/) | 88/88 | 0 ms | 100.00% | 17 MB | 99.33% |
| [Java · 基础解](Solution.java) | [官网通过](https://leetcode.cn/problems/find-first-and-last-position-of-element-in-sorted-array/submissions/764168519/) | 88/88 | 0 ms | 100.00% | 47.5 MB | 30.18% |
| [Java · 对照解](Alternative.java) | [官网通过](https://leetcode.cn/problems/find-first-and-last-position-of-element-in-sorted-array/submissions/764231070/) | 88/88 | 0 ms | 100.00% | 47.4 MB | 43.22% |

</div>

## 分别寻找等值段的左边界和右开边界

先用 bisect_left 定位第一个不小于目标的位置，确认命中后，从这里继续找第一个严格大于目标的位置，将其减一得到最右下标。

### 手推一例

输入为 `nums = [1,3,3,3,6]`，`target = 3`。

输出 `[1,3]`。

第一个不小于 3 的位置是 1，第一个严格大于 3 的位置是 4。目标区间的右端取后者减一，得到闭区间 [1,3]。

### 为什么成立

有序性保证所有等值项连续。下界之前全小于目标，上界之后全大于目标，两条边界中间只能是目标值。

时间复杂度为 `O(log n)`，辅助空间为 `O(1)`。

### 边界条件

先二分命中一点再向两边线性扩展，在全相等输入上会退化成线性查找。空数组需先判下界是否越界。

### 如何选解法

找到目标后向两侧逐项走，遇到全是相同数字的数组会退化为 O(n)。左右边界分别二分可以保持 O(log n)。右边界直接寻找首个大于目标的位置，避免在固定宽度整数中计算最大值加一。

### Python 3 · 基础解

```python
from bisect import bisect_left, bisect_right


class Solution:
    def searchRange(self, nums, target):
        lo = bisect_left(nums, target)
        if lo == len(nums) or nums[lo] != target:
            return [-1, -1]
        return [lo, bisect_right(nums, target, lo) - 1]
```

## Python 3 · 命中一次后，分别向两侧二分

先找任意一个匹配位置。命中之前已经排除的区间中不存在目标，所以左边界只在当前左半区寻找，右边界只在当前右半区寻找。右侧二分使用向上取整的中点，确保区间持续缩小。时间 O(log(n+1))，辅助空间 O(1)。

### Python 3 · 对照解

```python
class Solution:
    def searchRange(self, nums, target):
        lo, hi = 0, len(nums) - 1
        while lo <= hi:
            mid = (lo + hi) // 2
            if nums[mid] < target:
                lo = mid + 1
            elif nums[mid] > target:
                hi = mid - 1
            else:
                left = right = mid
                while lo < left:
                    i = (lo + left) // 2
                    if nums[i] == target:
                        left = i
                    else:
                        lo = i + 1
                while right < hi:
                    i = (right + hi + 1) // 2
                    if nums[i] == target:
                        right = i
                    else:
                        hi = i - 1
                return [left, right]
        return [-1, -1]
```

## C++ 与 Java 的实现细节

分别找第一处大于等于目标和第一处严格大于目标的位置，后者减一得到右端点。无需对目标值加一，可处理最大整数。时间 O(log n)，空间 O(1)。

### C++ · 基础解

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

## C++ · 命中一次后，分别向两侧二分

先找任意一个匹配位置。命中之前已经排除的区间中不存在目标，所以左边界只在当前左半区寻找，右边界只在当前右半区寻找。右侧二分使用向上取整的中点，确保区间持续缩小。时间 O(log(n+1))，辅助空间 O(1)。

### C++ · 对照解

```cpp
class Solution {
public:
    vector<int> searchRange(vector<int>& nums, int target) {
        int lo = 0, hi = nums.size();
        --hi;
        while (lo <= hi) {
            int mid = (lo + hi) / 2;
            if (nums[mid] < target)
                lo = mid + 1;
            else if (nums[mid] > target)
                hi = mid - 1;
            else {
                int left = mid, right = mid;
                while (lo < left) {
                    int i = (lo + left) / 2;
                    if (nums[i] == target)
                        left = i;
                    else
                        lo = i + 1;
                }
                while (right < hi) {
                    int i = (right + hi + 1) / 2;
                    if (nums[i] == target)
                        right = i;
                    else
                        hi = i - 1;
                }
                return {left, right};
            }
        }
        return {-1, -1};
    }
};
```

## Java 实现

### Java · 基础解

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

## Java · 命中一次后，分别向两侧二分

先找任意一个匹配位置。命中之前已经排除的区间中不存在目标，所以左边界只在当前左半区寻找，右边界只在当前右半区寻找。右侧二分使用向上取整的中点，确保区间持续缩小。时间 O(log(n+1))，辅助空间 O(1)。

### Java · 对照解

```java
class Solution {
    public int[] searchRange(int[] nums, int target) {
        int lo = 0, hi = nums.length - 1;
        while (lo <= hi) {
            int mid = (lo + hi) / 2;
            if (nums[mid] < target)
                lo = mid + 1;
            else if (nums[mid] > target)
                hi = mid - 1;
            else {
                int left = mid, right = mid;
                while (lo < left) {
                    int i = (lo + left) / 2;
                    if (nums[i] == target)
                        left = i;
                    else
                        lo = i + 1;
                }
                while (right < hi) {
                    int i = (right + hi + 1) / 2;
                    if (nums[i] == target)
                        right = i;
                    else
                        hi = i - 1;
                }
                return new int[] {left, right};
            }
        }
        return new int[] {-1, -1};
    }
}
```

## 本地复核

Python 3 · 基础解 通过 3 + 45 组、Python 3 · 对照解 通过 3 + 45 组、C++ · 基础解 通过 3 + 9 组、C++ · 对照解 通过 3 + 9 组、Java · 基础解 通过 3 + 9 组、Java · 对照解 通过 3 + 9 组。

另用[手推例子](../examples.json)和边界输入逐版复核，这些检查单独统计。

本题另有 5,544 组输入用于[专项测试](../check_ordered.py)。在 Hot 100 目录运行 `python3 -B check_ordered.py --only 34` 可复测本题所有版本。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
