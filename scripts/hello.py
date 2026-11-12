class Solution:
    def spiralOrder(self, matrix: list[list[int]]) -> list[int]:
        #右下左上
        ans=[]
        m=len(matrix)
        n=len(matrix[0])
        visited = [[0]*n for _ in range(m)]
        x=0
        y=0
        cur=0
        #终止条件不用自己操心，因为总共就有m*n个元素
        for i in range(m*n):
            ans.append(matrix[x][y])
            visited[x][y]=1
            if cur%4==0:#往右
                if y<n-1 and visited[x][y+1]==0:#还能往右
                    y+=1
                else:cur+=1#换方向
            #往下
            elif cur%4==1 and vi:
                if x<m-1:
                    x+=1
                else:
                    cur+=1
            #往左
            elif cur%4==2:
                if y>=1:
                    y-=1
                else:cur+=1
            #往上
            elif cur%4==3:
                if x>=1:
                    x-=1
                else:
                    cur+=1
        return ans