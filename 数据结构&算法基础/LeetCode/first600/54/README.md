# 54. 螺旋矩阵

中等 · 算法 · [原题](https://leetcode.cn/problems/spiral-matrix/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../53/README.md) · [下一题](../55/README.md)

按顺时针螺旋次序读出矩阵中的所有元素。

Python 3 推荐先看[对照解](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/spiral-matrix/submissions/764027675/) | 27/27 | 1 ms | 2.90% | 19.2 MB | 43.81% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/spiral-matrix/submissions/764031627/) | 27/27 | 0 ms | 100.00% | 18.9 MB | 99.49% |
| [C++](solution.cpp) | [官网通过](https://leetcode.cn/problems/spiral-matrix/submissions/764169657/) | 27/27 | 0 ms | 100.00% | 9.2 MB | 54.22% |
| [Java](Solution.java) | [官网通过](https://leetcode.cn/problems/spiral-matrix/submissions/764169714/) | 27/27 | 0 ms | 100.00% | 42.3 MB | 59.03% |

</div>

## 沿四条边走完一圈再收紧边界

当前未访问区域由上下左右四个边界描述。每走完一条边，马上把它从未访问区域中排除。底边和左边只在仍有对应行或列时读取。

### 为什么成立

每次收缩都精确删除已经输出的一行或一列，未访问区域始终为矩形。边界交叉后矩形为空，每格恰好出现一次。

时间复杂度为 `O(mn)`，辅助空间为 `O(1) 不含输出`。

### 边界条件

最后一圈只剩一行时，如果无条件走回底边，就会重复输出这一行。

### Python 3 · 基础解

```python
class Solution:
    def spiralOrder(self, matrix: list[list[int]]) -> list[int]:
        result = []
        top, bottom = 0, len(matrix) - 1
        left, right = 0, len(matrix[0]) - 1
        while top <= bottom and left <= right:
            for j in range(left, right + 1):
                result.append(matrix[top][j])
            top += 1
            for i in range(top, bottom + 1):
                result.append(matrix[i][right])
            right -= 1
            if top <= bottom:
                for j in range(right, left - 1, -1):
                    result.append(matrix[bottom][j])
                bottom -= 1
            if left <= right:
                for i in range(bottom, top - 1, -1):
                    result.append(matrix[i][left])
                left += 1
        return result
```

## 按行批量写入螺旋层

上下两条横边使用切片批量写入，左右两条竖边逐行访问。用左闭右开边界表示尚未访问的矩形。

每读完一条边就移除它，后续访问不会经过已经输出的角点。剩一行或一列时直接结束。

时间为 O(mn)，辅助空间为 O(n)。横向切片需要临时存放一行。若需要常数辅助空间，应保留逐项写入的主实现。

### Python 3 · 对照解

```python
class Solution:
    def spiralOrder(self, matrix):
        out = []
        top, left = 0, 0
        bottom, right = len(matrix), len(matrix[0])
        while top < bottom and left < right:
            out.extend(matrix[top][left:right])
            top += 1
            if top == bottom:
                break
            right -= 1
            for i in range(top, bottom):
                out.append(matrix[i][right])
            if left == right:
                break
            bottom -= 1
            out.extend(matrix[bottom][left:right][::-1])
            for i in range(bottom - 1, top - 1, -1):
                out.append(matrix[i][left])
            left += 1
        return out
```

## C++ 与 Java 的实现细节

依次收缩上、右、下、左边界，写入底边和左边前重新检查是否仍有剩余区域，避免单行或单列重复。时间 O(mn)，不计输出空间 O(1)。

### C++

```cpp
class Solution {
public:
    vector<int> spiralOrder(vector<vector<int>>& matrix) {
        vector<int> out;
        out.reserve(matrix.size() * matrix[0].size());
        int top = 0, bottom = matrix.size() - 1, left = 0, right = matrix[0].size() - 1;
        while (top <= bottom && left <= right) {
            for (int j = left; j <= right; j++) out.push_back(matrix[top][j]);
            top++;
            for (int i = top; i <= bottom; i++) out.push_back(matrix[i][right]);
            right--;
            if (top <= bottom) {
                for (int j = right; j >= left; j--) out.push_back(matrix[bottom][j]);
                bottom--;
            }
            if (left <= right) {
                for (int i = bottom; i >= top; i--) out.push_back(matrix[i][left]);
                left++;
            }
        }
        return out;
    }
};
```

### Java

```java
class Solution {
    public List<Integer> spiralOrder(int[][] matrix) {
        List<Integer> out = new ArrayList<>(matrix.length * matrix[0].length);
        int top = 0, bottom = matrix.length - 1, left = 0, right = matrix[0].length - 1;
        while (top <= bottom && left <= right) {
            for (int j = left; j <= right; j++) out.add(matrix[top][j]);
            top++;
            for (int i = top; i <= bottom; i++) out.add(matrix[i][right]);
            right--;
            if (top <= bottom) {
                for (int j = right; j >= left; j--) out.add(matrix[bottom][j]);
                bottom--;
            }
            if (left <= right) {
                for (int i = bottom; i >= top; i--) out.add(matrix[i][left]);
                left++;
            }
        }
        return out;
    }
}
```

## 本地复核

基础解 通过 2 + 45 组、对照解 通过 2 + 45 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
