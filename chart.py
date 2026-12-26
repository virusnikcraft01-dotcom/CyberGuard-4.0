"""Локальная диаграмма с общим масштабом, без дополнительных зависимостей."""
from PySide6.QtGui import QPainter,QColor,QFont
from PySide6.QtCore import QRectF,Qt
from PySide6.QtWidgets import QWidget
from scanner import MODES
class Bars(QWidget):
    def __init__(self):
        super().__init__()
        self.values=[]; self.maximum=100; self.suffix='%'
        self.setMinimumHeight(136)
    def update_data(self,values,maximum=100,suffix='%'):
        self.values=values;self.maximum=max(maximum,0.001);self.suffix=suffix;self.update()
    def paintEvent(self,event):
        p=QPainter(self);p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(),QColor('#141f32'))
        p.setFont(QFont('Segoe UI',10))
        if not self.values:
            p.setPen(QColor('#b1c3da'))
            p.drawText(self.rect(),Qt.AlignmentFlag.AlignCenter,'Запустите эксперимент для построения графика')
            return
        left=215; width=max(40,self.width()-left-115); step=(self.height()-16)/len(self.values)
        for i,(name,value) in enumerate(self.values):
            y=8+i*step
            p.setPen(QColor('#eaf1fa'));p.drawText(QRectF(10,y,200,step),Qt.AlignmentFlag.AlignVCenter,str(name))
            r=QRectF(left,y+5,width,max(5,step-10))
            p.fillRect(r,QColor('#25364d'))
            if isinstance(value,(int,float)):
                p.fillRect(QRectF(r.x(),r.y(),min(1,max(0,value/self.maximum))*r.width(),r.height()),QColor(['#78a6f2','#f1b878','#64dcc9'][i%3]))
                txt=f'{value:g} {self.suffix}'.strip()
            else: txt='н/д'
            p.drawText(QRectF(left+width+8,y,105,step),Qt.AlignmentFlag.AlignVCenter,txt)
