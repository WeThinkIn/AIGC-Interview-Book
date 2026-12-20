# 33. 搜索旋转排序数组

中等 · 算法 · [原题](https://leetcode.cn/problems/search-in-rotated-sorted-array/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../32/README.md) · [下一题](../34/README.md)

互异升序数组经过一次循环旋转，查找目标所在位置。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/search-in-rotated-sorted-array/submissions/764029736/) | 198/198 | 0 ms | 100.00% | 19.1 MB | 82.65% |
| [C++](solution.cpp) | [官网通过](https://leetcode.cn/problems/search-in-rotated-sorted-array/submissions/764168344/) | 198/198 | 0 ms | 100.00% | 14.9 MB | 67.39% |
| [Java](Solution.java) | [官网通过](https://leetcode.cn/problems/search-in-rotated-sorted-array/submissions/764168408/) | 198/198 | 0 ms | 100.00% | 43.1 MB | 62.66% |

</div>

## 利用旋转后仍然有序的半区间

检查中点是否命中，再比较左端与中点，判断左半部分是否有序。若目标处于这个有序范围内，就保留它，否则搜索另一侧。右侧有序时做对称判断。

### 为什么成立

一次旋转至多产生一个下降断点。以中点切开后至少有一侧仍是有序段，互异条件让端点范围足以确定目标是否可能落在其中。每步排除一半区间。

时间复杂度为 `O(log n)`，辅助空间为 `O(1)`。

### 边界条件

左端和中点重合时要使用小于等于。若允许重复值，端点相等可能无法确定有序侧，需额外处理。

### Python 3

```python
class Solution:
    def search(self, nums, target):
        lo, hi = 0, len(nums) - 1
        while lo <= hi:
            mid = (lo + hi) // 2
            if nums[mid] == target:
                return mid
            if nums[lo] <= nums[mid]:
                if nums[lo] <= target < nums[mid]:
                    hi = mid - 1
                else:
                    lo = mid + 1
            elif nums[mid] < target <= nums[hi]:
                lo = mid + 1
            else:
                hi = mid - 1
        return -1
```

## C++ 与 Java 的实现细节

无重复值时，中点两边至少有一边有序。先确认目标是否落在有序区间，再缩小一半。时间 O(log n)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    int search(vector<int>& nums, int target) {
        int lo = 0, hi = nums.size() - 1;
        while (lo <= hi) {
            int mid = (lo + hi) / 2;
            if (nums[mid] == target) return mid;
            if (nums[lo] <= nums[mid]) {
                if (nums[lo] <= target && target < nums[mid])
                    hi = mid - 1;
                else
                    lo = mid + 1;
            } else {
                if (nums[mid] < target && target <= nums[hi])
                    lo = mid + 1;
                else
                    hi = mid - 1;
            }
        }
        return -1;
    }
};
```

### Java

```java
class Solution {
    public int search(int[] nums, int target) {
        int lo = 0, hi = nums.length - 1;
        while (lo <= hi) {
            int mid = (lo + hi) / 2;
            if (nums[mid] == target)
                return mid;
            if (nums[lo] <= nums[mid]) {
                if (nums[lo] <= target && target < nums[mid])
                    hi = mid - 1;
                else
                    lo = mid + 1;
            } else {
                if (nums[mid] < target && target <= nums[hi])
                    lo = mid + 1;
                else
                    hi = mid - 1;
            }
        }
        return -1;
    }
}
```

## 本地复核

Python 3 通过 3 + 45 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
