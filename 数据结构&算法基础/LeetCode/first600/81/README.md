# 81. 搜索旋转排序数组 II

中等 · 算法 · [原题](https://leetcode.cn/problems/search-in-rotated-sorted-array-ii/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../80/README.md) · [下一题](../82/README.md)

判断含重复元素的旋转有序数组中是否出现目标值。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/search-in-rotated-sorted-array-ii/submissions/764035527/) | 286/286 | 0 ms | 100.00% | 19.5 MB | 32.56% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 端点相同时先消除二分歧义

先查中点。若左端、中点、右端三者相同，就缩去两个端点。其余情况下判断哪一半有序，再根据目标是否落在有序值域中缩小范围。

### 为什么成立

三点相同时，中点已经确认不等于目标，两端同样可以排除。消除这一歧义后，至少一侧能由端点顺序确定是否有序，可以安全删除不可能包含答案的一半。

时间复杂度为 `最坏 O(n)，每轮能排除半区时 O(log n)`，辅助空间为 `O(1)`。

### 边界条件

大量相同元素会使每轮只能推进常数个位置。例如数组中只有一个不同的值时，无法保证对数时间。

### Python 3

```python
class Solution:
    def search(self, nums: list[int], target: int) -> bool:
        lo, hi = 0, len(nums) - 1
        while lo <= hi:
            mid = (lo + hi) // 2
            x = nums[mid]
            if x == target:
                return True
            if nums[lo] == x == nums[hi]:
                lo += 1
                hi -= 1
            elif nums[lo] <= x:
                if nums[lo] <= target < x:
                    hi = mid - 1
                else:
                    lo = mid + 1
            elif x < target <= nums[hi]:
                lo = mid + 1
            else:
                hi = mid - 1
        return False
```

## C++ 与 Java 的实现细节

左右端点与中点都相等时，先排除两个已知不等于目标的端点。其余情况仍可按有序半区二分。大量重复值时最坏 O(n)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    bool search(vector<int>& nums, int target) {
        int l = 0, r = nums.size() - 1;
        while (l <= r) {
            int mid = (l + r) / 2;
            if (nums[mid] == target) return true;
            if (nums[l] == nums[mid] && nums[mid] == nums[r]) {
                l++;
                r--;
            } else if (nums[l] <= nums[mid]) {
                if (nums[l] <= target && target < nums[mid])
                    r = mid - 1;
                else
                    l = mid + 1;
            } else {
                if (nums[mid] < target && target <= nums[r])
                    l = mid + 1;
                else
                    r = mid - 1;
            }
        }
        return false;
    }
};
```

### Java

```java
class Solution {
    public boolean search(int[] nums, int target) {
        int l = 0, r = nums.length - 1;
        while (l <= r) {
            int mid = (l + r) / 2;
            if (nums[mid] == target)
                return true;
            if (nums[l] == nums[mid] && nums[mid] == nums[r]) {
                l++;
                r--;
            } else if (nums[l] <= nums[mid]) {
                if (nums[l] <= target && target < nums[mid])
                    r = mid - 1;
                else
                    l = mid + 1;
            } else {
                if (nums[mid] < target && target <= nums[r])
                    l = mid + 1;
                else
                    r = mid - 1;
            }
        }
        return false;
    }
}
```

## 本地复核

Python 3 通过 2 + 100 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
